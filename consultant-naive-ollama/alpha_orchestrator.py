import argparse
import requests
import json
import os
import time
import logging
import schedule
from datetime import datetime, timedelta
from typing import List, Dict
from requests.auth import HTTPBasicAuth
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import queue
from dataclasses import dataclass

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('alpha_orchestrator.log')
    ]
)
logger = logging.getLogger(__name__)

class AlphaOrchestrator:
    def __init__(self, credentials_path: str, api_url: str = "https://api.edgefn.net/v1/chat/completions"):
        self.sess = requests.Session()
        self.credentials_path = credentials_path
        self.api_url = api_url
        self.setup_auth(credentials_path)
        self.last_submission_date = None
        self.submission_log_file = "submission_log.json"
        self.load_submission_history()
        
        # Concurrency control
        self.max_concurrent_simulations = 3
        self.simulation_semaphore = threading.Semaphore(self.max_concurrent_simulations)
        self.running = True
        self.generator_process = None
        self.miner_process = None
        
        # Restart mechanism
        self.restart_interval = 1800  # 30 minutes in seconds
        self.last_restart_time = time.time()
        self.restart_thread = None
        
        # Log monitoring
        self.log_monitoring_active = False
        self.log_monitor_thread = None
        self.last_log_activity = time.time()
        self.log_inactivity_timeout = 40  # 5 minutes of inactivity triggers reset
        
    def setup_auth(self, credentials_path: str) -> None:
        """Set up authentication with WorldQuant Brain."""
        logger.info(f"Loading credentials from {credentials_path}")
        with open(credentials_path) as f:
            credentials = json.load(f)

        username, password = credentials
        self.sess.auth = HTTPBasicAuth(username, password)

        logger.info("Authenticating with WorldQuant Brain...")
        response = self.sess.post('https://api.worldquantbrain.com/authentication')
        logger.info(f"Authentication response status: {response.status_code}")

        if response.status_code != 201:
            raise Exception(f"Authentication failed: {response.text}")
        logger.info("Authentication successful")

    def load_submission_history(self):
        """Load submission history to track daily submissions."""
        if os.path.exists(self.submission_log_file):
            try:
                with open(self.submission_log_file, 'r') as f:
                    data = json.load(f)
                    self.last_submission_date = data.get('last_submission_date')
                    logger.info(f"Loaded submission history. Last submission: {self.last_submission_date}")
            except Exception as e:
                logger.warning(f"Could not load submission history: {e}")
                self.last_submission_date = None
        else:
            self.last_submission_date = None

    def save_submission_history(self):
        """Save submission history."""
        data = {
            'last_submission_date': self.last_submission_date,
            'updated_at': datetime.now().isoformat()
        }
        with open(self.submission_log_file, 'w') as f:
            json.dump(data, f, indent=2)

    def start_log_monitoring(self):
        """Start log monitoring in a separate thread."""
        if self.log_monitoring_active:
            logger.info("Log monitoring already active")
            return
        
        self.log_monitoring_active = True
        self.log_monitor_thread = threading.Thread(target=self._log_monitor_loop, daemon=True)
        self.log_monitor_thread.start()
        logger.info("Started log monitoring thread")

    def stop_log_monitoring(self):
        """Stop log monitoring."""
        self.log_monitoring_active = False
        if self.log_monitor_thread and self.log_monitor_thread != threading.current_thread():
            self.log_monitor_thread.join(timeout=5)
        logger.info("Stopped log monitoring")

    def _log_monitor_loop(self):
        """Log monitoring loop that checks for activity in alpha_generator_ollama.log."""
        while self.log_monitoring_active:
            if not self._check_log_activity():
                logger.warning("Log file inactivity detected.")
                self._trigger_log_inactivity_reset()
            time.sleep(30)  # Check every 30 seconds

    def _check_log_activity(self) -> bool:
        """Check if alpha_generator_ollama.log has recent activity."""
        log_file = 'alpha_generator_ollama.log'
        if not os.path.exists(log_file):
            return True  # If no log file, assume it's fine
        
        last_modified = os.path.getmtime(log_file)
        if time.time() - last_modified > self.log_inactivity_timeout:
            return False  # Inactive
        
        self.last_log_activity = time.time() # Update activity time
        return True

    def _trigger_log_inactivity_reset(self):
        """Trigger a complete application reset due to log inactivity."""
        logger.error("Log inactivity timeout reached. Forcing application reset.")
        # 避免在日志监控线程中直接调用reset
        if threading.current_thread() == self.log_monitor_thread:
            # 如果是日志监控线程，设置标志位让主线程处理
            self.need_reset = True
        else:
            self.force_application_reset()

    def start_restart_monitoring(self):
        """Start restart monitoring in a separate thread."""
        if not self.restart_thread or not self.restart_thread.is_alive():
            self.restart_thread = threading.Thread(target=self._restart_monitor_loop, daemon=True)
            self.restart_thread.start()
            logger.info("Restart monitoring started (30-minute intervals)")

    def _restart_monitor_loop(self):
        """Monitor and restart processes every 30 minutes."""
        while self.running:
            try:
                current_time = time.time()
                time_since_last_restart = current_time - self.last_restart_time
                
                if time_since_last_restart >= self.restart_interval:
                    logger.info(f"30 minutes elapsed since last restart, initiating restart...")
                    self.restart_all_processes()
                else:
                    remaining_time = self.restart_interval - time_since_last_restart
                    logger.debug(f"Next restart in {remaining_time/60:.1f} minutes")
                
                # Check every minute
                time.sleep(60)
                
            except Exception as e:
                logger.error(f"Error in restart monitoring: {e}")
                time.sleep(60)

    def force_application_reset(self):
        """Force a complete application reset."""
        logger.warning("Forcing application reset")
        self.restart_all_processes()

    def can_submit_today(self) -> bool:
        """Check if we can submit alphas today (only once per day)."""
        today = datetime.now().date().isoformat()
        
        if self.last_submission_date == today:
            logger.info(f"Already submitted today ({today}). Skipping submission.")
            return False
        
        logger.info(f"Can submit today. Last submission was: {self.last_submission_date}")
        return True

    def run_alpha_expression_miner(self, promising_alpha_file: str = "hopeful_alphas.json"):
        """Run alpha expression miner on promising alphas."""
        logger.info("Starting alpha expression miner on promising alphas...")
        
        if not os.path.exists(promising_alpha_file):
            logger.warning(f"Promising alphas file {promising_alpha_file} not found. Skipping mining.")
            return
        
        try:
            with open(promising_alpha_file, 'r') as f:
                promising_alphas = json.load(f)
            
            if not promising_alphas:
                logger.info("No promising alphas found. Skipping mining.")
                return
            
            logger.info(f"Found {len(promising_alphas)} promising alphas to mine")
            
            # Run alpha expression miner for each promising alpha
            # Note: The miner will automatically remove successfully mined alphas from hopeful_alphas.json
            for i, alpha_data in enumerate(promising_alphas, 1):
                expression = alpha_data.get('expression', '')
                if not expression:
                    continue
                
                logger.info(f"Mining alpha {i}/{len(promising_alphas)}: {expression[:100]}...")
                
                # Run the alpha expression miner as a subprocess
                try:
                    result = subprocess.run([
                        sys.executable, 'alpha_expression_miner.py',
                        '--expression', expression,
                        '--auto-mode',  # Run in automated mode
                        '--output-file', f'mining_results_{i}.json'
                    ], capture_output=True, text=True, timeout=40)
                    
                    if result.returncode == 0:
                        logger.info(f"Successfully mined alpha {i}")
                        # The alpha will be automatically removed from hopeful_alphas.json by the miner
                    else:
                        logger.error(f"Failed to mine alpha {i}: {result.stderr}")
                        # Failed alphas remain in hopeful_alphas.json for retry
                        
                except subprocess.TimeoutExpired:
                    logger.error(f"Mining alpha {i} timed out")
                except Exception as e:
                    logger.error(f"Error mining alpha {i}: {e}")
                
                # Small delay between mining operations
                time.sleep(5)
                
        except Exception as e:
            logger.error(f"Error running alpha expression miner: {e}")

    def run_alpha_submitter(self, batch_size: int = 10):
        """Run alpha submitter with daily rate limiting."""
        logger.info("Starting alpha submitter...")
        
        if not self.can_submit_today():
            return
        
        try:
            # Run the alpha submitter as a subprocess
            result = subprocess.run([
                sys.executable, 'successful_alpha_submitter.py',
                '--batch-size', str(batch_size),
                '--auto-mode'  # Run in automated mode
            ], capture_output=True, text=True, timeout=600)
            
            if result.returncode == 0:
                logger.info("Successfully completed alpha submission")
                # Update submission date
                self.last_submission_date = datetime.now().date().isoformat()
                self.save_submission_history()
            else:
                logger.error(f"Alpha submission failed: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            logger.error("Alpha submission timed out")
        except Exception as e:
            logger.error(f"Error running alpha submitter: {e}")

    def run_alpha_generator(self, batch_size: int = 10, sleep_time: int = 30):
        """Run the main alpha generator with Ollama."""
        logger.info("Starting alpha generator with Ollama...")
        
        try:
            # Run the alpha generator as a subprocess
            result = subprocess.run([
                sys.executable, 'alpha_generator_ollama.py',
                '--batch-size', str(batch_size),
                '--sleep-time', str(sleep_time),
                '--max-concurrent', str(self.max_concurrent_simulations)
            ], capture_output=True, text=True, timeout=3600)  # 1 hour timeout
            
            if result.returncode == 0:
                logger.info("Alpha generator completed successfully")
            else:
                logger.error(f"Alpha generator failed: {result.stderr}")
                
        except subprocess.TimeoutExpired:
            logger.error("Alpha generator timed out")
        except Exception as e:
            logger.error(f"Error running alpha generator: {e}")

    def start_alpha_generator_continuous(self, batch_size: int = 10, sleep_time: int = 30):
        """Start alpha generator in continuous mode as a background process."""
        logger.info("Starting alpha generator in continuous mode...")
        
        try:
            self.generator_process = subprocess.Popen([
                sys.executable, 'alpha_generator_ollama.py',
                '--batch-size', str(batch_size),
                '--sleep-time', str(sleep_time),
                '--max-concurrent', str(self.max_concurrent_simulations)
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            
            logger.info(f"Alpha generator started with PID: {self.generator_process.pid}")
            
        except Exception as e:
            logger.error(f"Error starting alpha generator: {e}")

    def restart_all_processes(self):
        """Restart all running processes to prevent stuck jobs."""
        logger.info("Restarting all processes to prevent stuck jobs...")
        
        # Stop current processes
        self.stop_processes()
        
        # Wait a moment for processes to terminate
        time.sleep(5)
        
        # Restart processes
        try:
            # Restart alpha generator
            logger.info("Restarting alpha generator...")
            self.start_alpha_generator_continuous(batch_size=10, sleep_time=30)
            
            logger.info("All processes restarted successfully")
            self.last_restart_time = time.time()
            
        except Exception as e:
            logger.error(f"Error during restart: {e}")
    
    def stop_processes(self):
        """Stop all running processes."""
        logger.info("Stopping all processes...")
        self.running = False
        
        # Stop restart thread
        if self.restart_thread and self.restart_thread.is_alive():
            logger.info("Stopping restart monitoring thread...")
        
        # Stop log monitoring
        self.stop_log_monitoring()
        
        if self.generator_process:
            logger.info("Terminating alpha generator process...")
            self.generator_process.terminate()
            try:
                self.generator_process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                logger.warning("Force killing alpha generator process...")
                self.generator_process.kill()
        
        if self.miner_process:
            logger.info("Terminating alpha miner process...")
            self.miner_process.terminate()
            try:
                self.miner_process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                logger.warning("Force killing alpha miner process...")
                self.miner_process.kill()

    def continuous_mining(self, mining_interval_hours: int = 6):
        """Run continuous mining with concurrent alpha generation and expression mining."""
        logger.info(f"Starting continuous mining with {mining_interval_hours}h intervals...")
        self.need_reset = False
        
        try:
            # Start log monitoring
            logger.info("Starting log monitoring...")
            self.start_log_monitoring()
            
            # Start restart monitoring
            logger.info("Starting restart monitoring...")
            self.start_restart_monitoring()
            
            # Start alpha generator in continuous mode
            self.start_alpha_generator_continuous(batch_size=10, sleep_time=30)
            
            # Schedule daily submission at 2 PM
            schedule.every().day.at("14:00").do(self.run_alpha_submitter)
            
            logger.info("Both alpha generator and expression miner are running concurrently")
            logger.info(f"Max concurrent simulations: {self.max_concurrent_simulations}")
            
            while self.running:
                try:
                    # 检查是否需要重置
                    if self.need_reset:
                        self.force_application_reset()
                        self.need_reset = False
                    # Run pending scheduled tasks
                    schedule.run_pending()
                    
                    # Check if generator process is still running
                    if self.generator_process and self.generator_process.poll() is not None:
                        logger.warning("Alpha generator process stopped, restarting...")
                        self.start_alpha_generator_continuous(batch_size=10, sleep_time=30)
                    
                    # Small delay before next cycle
                    time.sleep(60)
                    
                except KeyboardInterrupt:
                    logger.info("Received interrupt signal, stopping...")
                    break
                except Exception as e:
                    logger.error(f"Error in continuous mining: {e}")
                    time.sleep(40)  # Wait 5 minutes before retrying
                    
        finally:
            self.stop_processes()

def main():
    parser = argparse.ArgumentParser(description='Alpha Orchestrator - Manage alpha generation, mining, and submission')
    parser.add_argument('--credentials', type=str, default='./credential.txt',
                      help='Path to credentials file (default: ./credential.txt)')
    parser.add_argument('--api-url', type=str, default='https://api.edgefn.net/v1/chat/completions',
                      help='Baishan AI API URL (default: https://api.edgefn.net/v1/chat/completions)')
    parser.add_argument('--mode', type=str, choices=['daily', 'continuous', 'miner', 'submitter', 'generator', 'restart'],
                      default='continuous', help='Operation mode (default: continuous)')
    parser.add_argument('--mining-interval', type=int, default=6,
                      help='Mining interval in hours for continuous mode (default: 6)')
    parser.add_argument('--batch-size', type=int, default=10,
                      help='Batch size for operations (default: 10)')
    parser.add_argument('--max-concurrent', type=int, default=5,
                      help='Maximum concurrent simulations (default: 5)')
    parser.add_argument('--restart-interval', type=int, default=30,
                      help='Restart interval in minutes (default: 30)')
    parser.add_argument('--log-timeout', type=int, default=40,
                      help='Log inactivity timeout in seconds before reset (default: 300)')
    
    args = parser.parse_args()
    
    try:
        orchestrator = AlphaOrchestrator(args.credentials, args.api_url)
        orchestrator.max_concurrent_simulations = args.max_concurrent
        orchestrator.restart_interval = args.restart_interval * 60  # Convert minutes to seconds
        orchestrator.log_inactivity_timeout = args.log_timeout
        
        if args.mode == 'daily':
            orchestrator.daily_workflow()
        elif args.mode == 'continuous':
            orchestrator.continuous_mining(args.mining_interval)
        elif args.mode == 'miner':
            orchestrator.run_alpha_expression_miner()
        elif args.mode == 'submitter':
            orchestrator.run_alpha_submitter(args.batch_size)
        elif args.mode == 'generator':
            orchestrator.run_alpha_generator(args.batch_size)
        elif args.mode == 'restart':
            orchestrator.restart_all_processes()
            print("Manual restart completed")
            
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
