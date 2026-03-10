import argparse
import requests
import json
import os
import sys
from time import sleep
from requests.auth import HTTPBasicAuth
from typing import List, Dict, Optional
import time
import re
import logging
from queue import Queue
from threading import Thread
from concurrent.futures import ThreadPoolExecutor, as_completed
import random
from pydantic import BaseModel
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
load_dotenv()

def check_required_env_vars() -> bool:
    """检查必需的环境变量是否已设置"""
    required_vars = ["BAISHAN_API_KEY"]
    missing_vars = [var for var in required_vars if not os.getenv(var)]
    
    if missing_vars:
        print(f"❌ 错误: 缺少必需的环境变量: {', '.join(missing_vars)}")
        print("请在项目根目录的 .env 文件中设置这些变量，或直接设置环境变量。")
        print("示例 .env 文件内容:")
        print("BAISHAN_API_KEY=your_api_key_here")
        return False
    return True

# Configure logger
logger = logging.getLogger(__name__)

# Configure Ollama conversation logger
ollama_logger = logging.getLogger('ollama_conversation')
ollama_logger.setLevel(logging.INFO)
ollama_handler = logging.FileHandler('ollama_conversation.log')
ollama_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
ollama_logger.addHandler(ollama_handler)
ollama_logger.propagate = False  # Prevent duplicate logs

class AlphaExpressions(BaseModel):
    """Structured output schema for alpha expressions."""
    expressions: List[str]

class RetryQueue:
    def __init__(self, generator, max_retries=3, retry_delay=60):
        self.queue = Queue()
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.generator = generator  # Store reference to generator
        self.worker = Thread(target=self._process_queue, daemon=True)
        self.worker.start()
    
    def add(self, alpha: str, retry_count: int = 0):
        self.queue.put((alpha, retry_count))
    
    def _process_queue(self):
        while True:
            if not self.queue.empty():
                alpha, retry_count = self.queue.get()
                if retry_count >= self.max_retries:
                    logging.error(f"Max retries exceeded for alpha: {alpha}")
                    continue
                    
                try:
                    result = self.generator._test_alpha_impl(alpha)  # Use _test_alpha_impl to avoid recursion
                    if result.get("status") == "error" and "SIMULATION_LIMIT_EXCEEDED" in result.get("message", ""):
                        logging.info(f"Simulation limit exceeded, requeueing alpha: {alpha}")
                        time.sleep(self.retry_delay)
                        self.add(alpha, retry_count + 1)
                    else:
                        self.generator.results.append({
                            "alpha": alpha,
                            "result": result
                        })
                except Exception as e:
                    logging.error(f"Error processing alpha: {str(e)}")
                    
            time.sleep(1)  # Prevent busy waiting

class AlphaGenerator:
    def __init__(self, credentials_path: str, api_url: str = "https://api.edgefn.net/v1/chat/completions", max_concurrent: int = 2):
        self.sess = requests.Session()
        # 设置WorldQuant Brain认证
        self.credentials_path = credentials_path
        self.api_url = api_url
        # 从环境变量获取API密钥，如果不存在则报错
        self.api_key = os.getenv("BAISHAN_API_KEY")
        if not self.api_key:
            raise ValueError("BAISHAN_API_KEY 环境变量未设置。请在.env文件中设置或直接设置环境变量。")

        # 初始化WorldQuant认证
        self.setup_auth(credentials_path)

        # # 保存原始的认证信息，用于WorldQuant API调用
        # self.worldquant_auth = self.sess.auth

        self.results = []
        self.pending_results = {}
        self.retry_queue = RetryQueue(self)
        self.executor = ThreadPoolExecutor(max_workers=max_concurrent)
        self.model_name = "DeepSeek-R1-0528-Qwen3-8B" # Target model for Baishan API
        self.operation_count = 0  # Counter for VRAM cleanup operations
        self.vram_cleanup_interval = 5  # Perform VRAM cleanup every 5 batches
        
    def setup_auth(self, credentials_path: str) -> None:
        """Set up authentication with WorldQuant Brain."""
        logger.info(f"Loading credentials from {credentials_path}")
        with open(credentials_path) as f:
            credentials = json.load(f)

        username, password = credentials
        logger.info(f"Username: {username}")  # 注意：生产环境中不要记录实际凭据

        self.sess.auth = HTTPBasicAuth(username, password)

        logger.info("Authenticating with WorldQuant Brain...")
        response = self.sess.post('https://api.worldquantbrain.com/authentication')
        logger.info(f"Authentication response status: {response.status_code}")
        logger.info(f"Authentication response headers: {response.headers}")
        logger.info(f"Authentication response text: {response.text}")
        
        if response.status_code != 201:
            raise Exception(f"Authentication failed: {response.text}")
    
    def cleanup_vram(self):
        """Perform VRAM cleanup by forcing garbage collection and waiting."""
        try:
            import gc
            gc.collect()
            logging.info("Performed VRAM cleanup")
            # Add a small delay to allow GPU memory to be freed
            time.sleep(2)
        except Exception as e:
            logging.warning(f"VRAM cleanup failed: {e}")
        
    def get_data_fields(self) -> List[Dict]:
        datasets = ['fundamental6', 'fundamental2', 'analyst4', 'model16', 'model51', 'news12']
        all_fields = []
        
        base_params = {
            'delay': 1,
            'instrumentType': 'EQUITY',
            'limit': 20,
            'region': 'INDIA',
            'universe': 'TOP3000'
        }
        
        try:
            print("Requesting data fields from multiple datasets...")
            for dataset in datasets:
                # First get the count
                params = base_params.copy()
                params['dataset.id'] = dataset
                params['limit'] = 1  # Just to get count efficiently
                
                print(f"Getting field count for dataset: {dataset}")
                count_response = self.sess.get('https://api.worldquantbrain.com/data-fields', params=params)
                
                if count_response.status_code == 200:
                    count_data = count_response.json()
                    total_fields = count_data.get('count', 0)
                    print(f"Total fields in {dataset}: {total_fields}")
                    
                    if total_fields > 0:
                        # Generate random offset
                        max_offset = max(0, total_fields - base_params['limit'])
                        random_offset = random.randint(0, max_offset)
                        
                        # Fetch random subset
                        params['offset'] = random_offset
                        params['limit'] = min(20, total_fields)  # Don't exceed total fields
                        
                        print(f"Fetching fields for {dataset} with offset {random_offset}")
                        response = self.sess.get('https://api.worldquantbrain.com/data-fields', params=params)
                        
                        if response.status_code == 200:
                            data = response.json()
                            fields = data.get('results', [])
                            print(f"Found {len(fields)} fields in {dataset}")
                            all_fields.extend(fields)
                        else:
                            print(f"Failed to fetch fields for {dataset}: {response.text[:500]}")
                else:
                    print(f"Failed to get count for {dataset}: {count_response.text[:500]}")
            
            # Remove duplicates if any
            unique_fields = {field['id']: field for field in all_fields}.values()
            print(f"Total unique fields found: {len(unique_fields)}")
            return list(unique_fields)
            
        except Exception as e:
            logger.error(f"Failed to fetch data fields: {e}")
            return []

    def get_operators(self) -> List[Dict]:
        print("Requesting operators...")
        response = self.sess.get('https://api.worldquantbrain.com/operators')
        print(f"Operators response status-----: {response.status_code}")
        print(f"Operators response: {response.text[:500]}...")  # Print first 500 chars

        if response.status_code != 200:
            raise Exception(f"Failed to get operators: {response.text}")
        
        data = response.json()
        # The operators endpoint might return a direct array instead of an object with 'items' or 'results'
        if isinstance(data, list):
            return data
        elif 'results' in data:
            return data['results']
        else:
            raise Exception(f"Unexpected operators response format. Response: {data}")

    def clean_alpha_ideas(self, ideas: List[str]) -> List[str]:
        """Clean and validate alpha ideas, keeping only valid expressions."""
        cleaned_ideas = []
        
        for idea in ideas:
            # Skip if idea is just a number or single word
            if re.match(r'^\d+\.?$|^[a-zA-Z]+$', idea):
                continue
            
            # Skip if idea is a description (contains common English words)
            common_words = ['it', 'the', 'is', 'are', 'captures', 'provides', 'measures']
            if any(word in idea.lower() for word in common_words):
                continue
            
            # Verify idea contains valid operators/functions
            valid_functions = ['ts_mean', 'divide', 'subtract', 'add', 'multiply', 'zscore', 
                              'ts_rank', 'ts_std_dev', 'rank', 'log', 'sqrt']
            if not any(func in idea for func in valid_functions):
                continue
            
            cleaned_ideas.append(idea)  # Just append the expression string
        
        return cleaned_ideas

    def generate_alpha_ideas_with_ollama(self, data_fields: List[Dict], operators: List[Dict], target_count: int = 100) -> List[str]:
        """Generate alpha ideas using Ollama with FinGPT model."""
        print("Organizing operators by category...")
        operator_by_category = {}
        for op in operators:
            category = op['category']
            if category not in operator_by_category:
                operator_by_category[category] = []
            operator_by_category[category].append({
                'name': op['name'],
                'type': op.get('type', 'SCALAR'),
                'definition': op['definition'],
                'description': op['description']
            })

        try:
            # Clear tested expressions if we hit token limit in previous attempt
            if hasattr(self, '_hit_token_limit'):
                logger.info("Clearing tested expressions due to previous token limit")
                self.results = []
                delattr(self, '_hit_token_limit')

            # Randomly sample ~60% of operators from each category
            sampled_operators = {}
            for category, ops in operator_by_category.items():
                sample_size = max(1, int(len(ops) * 0.5))  # At least 1 operator per category
                sampled_operators[category] = random.sample(ops, sample_size)

            print("Preparing prompt for FinGPT...")
            # Format operators with their types, definitions, and descriptions
            def format_operators(ops):
                formatted = []
                for op in ops:
                    formatted.append(f"{op['name']} ({op['type']})\n"
                                   f"  Definition: {op['definition']}\n"
                                   f"  Description: {op['description']}")
                return formatted

            prompt = f"""Generate {target_count} unique alpha factor expressions using the available operators and data fields. Return the expressions as a JSON array.

Available Data Fields:
{[field['id'] for field in data_fields]}

Available Operators by Category:
Time Series:
{chr(10).join(format_operators(sampled_operators.get('Time Series', [])))}

Cross Sectional:
{chr(10).join(format_operators(sampled_operators.get('Cross Sectional', [])))}

Arithmetic:
{chr(10).join(format_operators(sampled_operators.get('Arithmetic', [])))}

Logical:
{chr(10).join(format_operators(sampled_operators.get('Logical', [])))}

Vector:
{chr(10).join(format_operators(sampled_operators.get('Vector', [])))}

Transformational:
{chr(10).join(format_operators(sampled_operators.get('Transformational', [])))}

Group:
{chr(10).join(format_operators(sampled_operators.get('Group', [])))}

Requirements:
1. Let your intuition guide you.
2. Use the operators and data fields to create a unique and potentially profitable alpha factor.
3. Anything is possible 42.
4. Return as JSON with expressions array.

Tips: 
- You can use semi-colons to separate expressions.
- Pay attention to operator types (SCALAR, VECTOR, MATRIX) for compatibility.
- Study the operator definitions and descriptions to understand their behavior.

Example expressions:
- ts_std_dev(cashflow_op, 180)
- rank(divide(revenue, assets))
- market_ret = ts_product(1+group_mean(returns,1,market),250)-1;rfr = vec_avg(fnd6_newqeventv110_optrfrq);expected_return = rfr+beta_last_360_days_spy*(market_ret-rfr);actual_return = ts_product(returns+1,250)-1;actual_return-expected_return

Return as JSON with expressions array.
"""

            # Log the prompt to conversation file
            ollama_logger.info("=" * 80)
            ollama_logger.info("Remote CONVERSATION START")
            ollama_logger.info("=" * 80)
            ollama_logger.info(f"PROMPT (Target: {target_count} expressions):")
            ollama_logger.info("-" * 40)
            ollama_logger.info(prompt)
            ollama_logger.info("-" * 40)

            # Prepare Ollama API request with structured output
            model_name = self.model_name
            data = {
                'model': model_name,
                'messages': [
                    {'role': 'user', 'content': prompt}
                ],
                'temperature': 0.6,
                'top_p': 0.9,
                'max_tokens': 1000,
                # 'num_predict': 1000,  # Use num_predict instead of max_tokens for Ollama
                'format': AlphaExpressions.model_json_schema()  # Use structured output
            }

            try:
                # 创建新的会话用于白山API调用
                baishan_sess = requests.Session()
                baishan_sess.headers.update({
                    'Authorization': f'Bearer {self.api_key}',
                    'Content-Type': 'application/json',
                    'Accept': 'application/json'
                })

                # 设置请求超时和重试
                baishan_sess.timeout = (10, 60)  # 连接超时10秒，读取超时60秒

                response = baishan_sess.post(
                    self.api_url,
                    json=data,
                    timeout=60
                )
                response.raise_for_status()  # 检查请求是否成功
                
                response_data = response.json()
                content = response_data.get('choices', [{}])[0].get('message', {}).get('content', '')
                logging.info(f"--- RESPONSE ---\n{content}\n")

                if not content:
                    logging.error("API response was empty.")
                    return []
                    
            except requests.exceptions.RequestException as e:
                logging.error(f"Error calling Baishan AI API: {e}")
                return []

            # Attempt to parse the JSON content
            try:
                # The content might be a string containing JSON, so we parse it.
                alpha_ideas_json = json.loads(content)
                if 'expressions' not in alpha_ideas_json or not isinstance(alpha_ideas_json['expressions'], list):
                    raise ValueError("Missing 'expressions' key or value is not a list.")

                return self.clean_alpha_ideas(alpha_ideas_json['expressions'])
            except (json.JSONDecodeError, ValueError) as e:
                logging.error(f"Failed to parse JSON from API response: {e}")
                logging.error(f"Raw content: {content}")
                return []

        except requests.exceptions.RequestException as e:
            logging.error(f"Error communicating with API: {e}")
            return []

    def format_operators(self, operators: List[Dict]) -> str:
        """Format operators for the prompt."""
        formatted = []
        for op in operators:
            formatted.append(f"{op['name']} ({op['type']})\n"
                             f"  Definition: {op['definition']}\n"
                             f"  Description: {op['description']}")
        return '\n'.join(formatted)

def extract_expressions(alphas):
    """Extract expressions from submitted alphas"""
    expressions = []
    for alpha in alphas:
        if alpha.get("regular") and alpha["regular"].get("code"):
            expressions.append({
                "expression": alpha["regular"]["code"],
                "performance": {
                    "sharpe": alpha["is"].get("sharpe", 0),
                    "fitness": alpha["is"].get("fitness", 0)
                }
            })
    return expressions

def is_similar_to_existing(new_expression, existing_expressions, similarity_threshold=0.7):
    """Check if new expression is too similar to existing ones"""
    for existing in existing_expressions:
        # Basic similarity checks
        if new_expression == existing["expression"]:
            return True

        # Check for structural similarity
        if structural_similarity(new_expression, existing["expression"]) > similarity_threshold:
            return True

    return False

def calculate_similarity(expr1: str, expr2: str) -> float:
    """Calculate similarity between two expressions using token-based comparison."""
    # Normalize expressions
    expr1_tokens = set(tokenize_expression(normalize_expression(expr1)))
    expr2_tokens = set(tokenize_expression(normalize_expression(expr2)))

    if not expr1_tokens or not expr2_tokens:
        return 0.0

    # Calculate Jaccard similarity
    intersection = len(expr1_tokens.intersection(expr2_tokens))
    union = len(expr1_tokens.union(expr2_tokens))

    return intersection / union

def structural_similarity(expr1, expr2):
    """Calculate structural similarity between two expressions"""
    return calculate_similarity(expr1, expr2)  # Use our new similarity function

def normalize_expression(expr):
    """Normalize expression for comparison"""
    # Remove whitespace and convert to lowercase
    expr = re.sub(r'\s+', '', expr.lower())
    return expr

def tokenize_expression(expr):
    """Split expression into meaningful tokens"""
    # Split on operators and parentheses while keeping them
    tokens = re.findall(r'[\w._]+|[(),*/+-]', expr)
    return tokens

def generate_alpha():
    """Generate new alpha expression"""
    api_key = os.environ.get('BAISHAN_API_KEY')
    api_url = os.environ.get('BAISHAN_API_URL', 'https://api.baishan.ai/v1/chat/completions')
    generator = AlphaGenerator(api_key, api_url)

    # Fetch existing alphas first
    submitted_alphas = generator.fetch_submitted_alphas()
    existing_expressions = extract_expressions(submitted_alphas)

    max_attempts = 50
    attempts = 0

    while attempts < max_attempts:
        ideas = generator.generate_alpha_ideas(generator.get_data_fields(), generator.get_operators(), target_count=5)  # Generate 5 for single alpha
        for idea in ideas:
            if not is_similar_to_existing(idea, existing_expressions):
                logging.info(f"Generated unique expression: {idea}")
                return idea

        attempts += 1
        logging.debug(f"Attempt {attempts}: All expressions were too similar")

    logging.warning("Failed to generate unique expression after maximum attempts")
    return None

def main():
    parser = argparse.ArgumentParser(description='Generate and test alpha factors using WorldQuant Brain API with Remote/DeepSeek-R1-0528-Qwen3-8B')
    parser.add_argument('--credentials', type=str, default='./credential.txt',
                      help='Path to credentials file (default: ./credential.txt)')
    parser.add_argument('--output-dir', type=str, default='./results',
                      help='Directory to save results (default: ./results)')
    parser.add_argument('--batch-size', type=int, default=10,
                      help='Number of alpha factors to simulate per batch (default: 10)')
    parser.add_argument('--sleep-time', type=int, default=60,
                      help='Sleep time between batches in seconds (default: 60)')
    parser.add_argument('--log-level', type=str, default='INFO',
                      choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                      help='Set the logging level (default: INFO)')
    parser.add_argument('--api-url', type=str, default='https://api.edgefn.net/v1/chat/completions',
                      help='Remote API URL (default: https://api.edgefn.net/v1/chat/completions)')
    parser.add_argument('--model', type=str, default='DeepSeek-R1-0528-Qwen3-8B',
                      help='Model to use with Baishan AI API (default: DeepSeek-R1-0528-Qwen3-8B)')
    parser.add_argument('--max-concurrent', type=int, default=5,
                      help='Maximum concurrent simulations (default: 5)')
    
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),  # Log to console
            logging.FileHandler('alpha_generator_ollama.log')  # Also log to file
        ]
    )
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Initialize alpha generator with Ollama
        generator = AlphaGenerator(args.credentials, args.api_url, args.max_concurrent)
        generator.model_name = args.model  # Set the model name
        generator.initial_model = args.model  # Set the initial model for reset
        
        # Get data fields and operators once
        print("Fetching data fields and operators...")
        data_fields = generator.get_data_fields()
        operators = generator.get_operators()
        
        batch_number = 1
        total_successful = 0
        
        print(f"Starting continuous alpha mining with batch size {args.batch_size}")
        print(f"Results will be saved to {args.output_dir}")
        print(f"Using Baishan AI API at {args.api_url}")
        print(f"Using model: {args.model}")
        
        while True:
            try:
                logging.info(f"\nProcessing batch #{batch_number}")
                logging.info("-" * 50)
                
                # Generate 100 alpha ideas using Ollama (regardless of batch_size)
                alpha_ideas = generator.generate_alpha_ideas_with_ollama(data_fields, operators, 100)
                logging.info(f"Generated {len(alpha_ideas)} alpha ideas, will process in batches of {args.batch_size}")
                
                # Process alpha ideas in smaller batches for simulation
                total_batch_successful = 0
                for i in range(0, len(alpha_ideas), args.batch_size):
                    batch = alpha_ideas[i:i + args.batch_size]
                    logging.info(f"Processing batch {i//args.batch_size + 1}/{(len(alpha_ideas)-1)//args.batch_size + 1} ({len(batch)} alphas)")
                    batch_successful = generator.test_alpha_batch(batch)
                    total_batch_successful += batch_successful
                    logging.info(f"Batch {i//args.batch_size + 1} completed: {batch_successful} successful")
                
                total_successful += total_batch_successful
                
                # Perform VRAM cleanup every few batches
                generator.operation_count += 1
                if generator.operation_count % generator.vram_cleanup_interval == 0:
                    generator.cleanup_vram()
                
                # Save batch results
                results = generator.get_results()
                timestamp = int(time.time())
                output_file = os.path.join(args.output_dir, f'batch_{batch_number}_{timestamp}.json')
                with open(output_file, 'w') as f:
                    json.dump(results, f, indent=2)
                
                logging.info(f"Batch {batch_number} results saved to {output_file}")
                logging.info(f"Batch successful: {batch_successful}")
                logging.info(f"Total successful alphas: {total_successful}")
                
                batch_number += 1
                
                # Sleep between batches
                print(f"Sleeping for {args.sleep_time} seconds...")
                sleep(args.sleep_time)
                
            except Exception as e:
                logging.error(f"Error in batch {batch_number}: {str(e)}")
                logging.info("Sleeping for 5 minutes before retrying...")
                sleep(300)
                continue
        
    except KeyboardInterrupt:
        logging.info("\nStopping alpha mining...")
        logging.info(f"Total batches processed: {batch_number - 1}")
        logging.info(f"Total successful alphas: {total_successful}")
        return 0
        
    except Exception as e:
        logging.error(f"Fatal error: {str(e)}")
        return 1

if __name__ == "__main__":
    exit(main())
