#!/usr/bin/env python3
"""
Health check script for Naive-Ollma Docker setup
"""

import requests
import json
import sys
import os
from requests.auth import HTTPBasicAuth

def check_baishan_api():
    """Check if the Baishan AI API is accessible and the API key is set."""
    print("🔍 Checking Baishan AI API...")
    
    api_key = os.getenv("BAISHAN_API_KEY")
    if not api_key:
        print("❌ BAISHAN_API_KEY environment variable not set.")
        return False
    
    print("✅ BAISHAN_API_KEY is set.")

    try:
        headers = {
            "Authorization": f"Bearer {api_key}", 
            "Content-Type": "application/json"
        }
        # A lightweight request to check connectivity and authentication
        response = requests.post("https://api.edgefn.net/v1/chat/completions", headers=headers, json={"model": "DeepSeek-R1-0528-Qwen3-8B", "messages": [{"role": "user", "content": "ping"}]}, timeout=10)
        
        if response.status_code == 200:
            print("✅ Baishan AI API is accessible and authentication is likely valid.")
            return True
        elif response.status_code == 401:
            print("❌ Baishan AI API authentication failed (401 Unauthorized). Check your API key.")
            return False
        else:
            print(f"❌ Baishan AI API returned status {response.status_code}: {response.text[:100]}...")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"❌ Cannot connect to Baishan AI API: {e}")
        return False

def check_worldquant_credentials():
    """Check if WorldQuant Brain credentials are valid"""
    print("🔍 Checking WorldQuant Brain credentials...")
    
    if not os.path.exists("credential.txt"):
        print("❌ credential.txt not found")
        return False
    
    try:
        with open("credential.txt") as f:
            credentials = json.load(f)
        
        if not isinstance(credentials, list) or len(credentials) != 2:
            print("❌ Invalid credential format. Expected: [\"username\", \"password\"]")
            return False
        
        username, password = credentials
        
        # Test authentication
        session = requests.Session()
        session.auth = HTTPBasicAuth(username, password)
        
        response = session.post('https://api.worldquantbrain.com/authentication', timeout=30)
        
        if response.status_code == 201:
            print("✅ WorldQuant Brain authentication successful")
            return True
        else:
            print(f"❌ WorldQuant Brain authentication failed: {response.status_code}")
            print(f"   Response: {response.text[:200]}...")
            return False
            
    except json.JSONDecodeError:
        print("❌ Invalid JSON in credential.txt")
        return False
    except Exception as e:
        print(f"❌ Error checking credentials: {e}")
        return False

def check_docker_services():
    """Check if Docker services are running"""
    print("🔍 Checking Docker services...")
    
    try:
        import subprocess
        result = subprocess.run(
            ["docker-compose", "ps"], 
            capture_output=True, 
            text=True, 
            timeout=10
        )
        
        if result.returncode == 0:
            if "Up" in result.stdout:
                print("✅ Docker services are running")
                return True
            else:
                print("⚠️  Docker services are not running")
                return False
        else:
            print(f"❌ Error checking Docker services: {result.stderr}")
            return False
            
    except FileNotFoundError:
        print("❌ docker-compose not found. Is Docker installed?")
        return False
    except Exception as e:
        print(f"❌ Error checking Docker services: {e}")
        return False

def test_api_generation():
    """Test if the Baishan AI API can generate responses."""
    print("🔍 Testing Baishan AI API generation...")
    
    api_key = os.getenv("BAISHAN_API_KEY")
    if not api_key:
        print("❌ BAISHAN_API_KEY not set, skipping generation test.")
        return False

    try:
        headers = {
            "Authorization": f"Bearer {api_key}", 
            "Content-Type": "application/json"
        }
        data = {
            "model": "DeepSeek-R1-0528-Qwen3-8B",
            "messages": [{"role": "user", "content": "Generate a simple alpha factor expression."}]
        }

        response = requests.post("https://api.edgefn.net/v1/chat/completions", headers=headers, json=data, timeout=60)
        
        if response.status_code == 200:
            result = response.json()
            if 'choices' in result and len(result['choices']) > 0:
                print("✅ Baishan AI API generation test successful.")
                return True
            else:
                print(f"❌ Unexpected API response format: {result}")
                return False
        else:
            print(f"❌ API generation test failed with status {response.status_code}: {response.text[:100]}...")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f"❌ Error testing API generation: {e}")
        return False

def main():
    """Run all health checks"""
    print("🏥 Naive-Ollma Health Check")
    print("=" * 40)
    
    checks = [
        ("Baishan AI API", check_baishan_api),
        ("API Generation", test_api_generation),
        ("WorldQuant Credentials", check_worldquant_credentials),
    ]
    
    results = []
    
    for name, check_func in checks:
        print(f"\n{name}:")
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"❌ Error in {name} check: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 40)
    print("📊 Health Check Summary:")
    
    all_passed = True
    for name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"   {name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 40)
    if all_passed:
        print("🎉 All checks passed! Your setup is ready to go.")
        print("   Run: docker-compose up -d")
        return 0
    else:
        print("⚠️  Some checks failed. Please review the issues above.")
        print("   Check the README_Docker.md for troubleshooting tips.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
