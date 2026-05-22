#!/usr/bin/env python3
"""
TruthShield API Testing Script
Tests all major endpoints and AI engines
"""
import requests
import json
import time
import sys
from pathlib import Path

BASE_URL = "http://localhost:8000"

def print_section(title):
    """Print a formatted section header."""
    print("\n" + "="*60)
    print(f"  {title}")
    print("="*60)

def test_health():
    """Test health endpoint."""
    print_section("Testing Health Endpoint")
    
    try:
        response = requests.get(f"{BASE_URL}/health")
        response.raise_for_status()
        
        health = response.json()
        print(f"✅ Status: {health['status']}")
        print(f"   CPU: {health['cpu_percent']:.1f}%")
        print(f"   Memory: {health['memory_percent']:.1f}%")
        print(f"   GPU Available: {health['gpu_available']}")
        
        return True
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False

def test_metrics():
    """Test metrics endpoint."""
    print_section("Testing Metrics Endpoint")
    
    try:
        response = requests.get(f"{BASE_URL}/metrics")
        response.raise_for_status()
        
        metrics = response.text
        print(f"✅ Metrics retrieved ({len(metrics)} bytes)")
        print(f"   Sample metrics:")
        for line in metrics.split('\n')[:5]:
            if line and not line.startswith('#'):
                print(f"   {line}")
        
        return True
    except Exception as e:
        print(f"❌ Metrics check failed: {e}")
        return False

def test_stats():
    """Test statistics endpoint."""
    print_section("Testing Statistics Endpoint")
    
    try:
        response = requests.get(f"{BASE_URL}/api/stats")
        response.raise_for_status()
        
        stats = response.json()
        print(f"✅ Statistics retrieved")
        print(f"   Total Analyses: {stats['total_analyses']}")
        print(f"   Recent Analyses: {len(stats['recent_analyses'])}")
        
        return True
    except Exception as e:
        print(f"❌ Statistics check failed: {e}")
        return False

def create_test_file(content, filename):
    """Create a temporary test file."""
    test_dir = Path("test_files")
    test_dir.mkdir(exist_ok=True)
    
    filepath = test_dir / filename
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    
    return filepath

def test_text_analysis():
    """Test text analysis with fake news detection."""
    print_section("Testing Text Analysis (Fake News Detection)")
    
    # Create test text file
    test_text = """
    Breaking News: Scientists have discovered a revolutionary cure for all diseases.
    This miracle treatment will be available next week and costs only $10.
    Pharmaceutical companies are trying to hide this information from the public.
    Share this message with everyone you know before it gets deleted!
    """
    
    filepath = create_test_file(test_text, "test_news.txt")
    
    try:
        with open(filepath, "rb") as f:
            files = {"file": ("test_news.txt", f, "text/plain")}
            response = requests.post(f"{BASE_URL}/upload", files=files)
            response.raise_for_status()
        
        upload_result = response.json()
        job_id = upload_result["job_id"]
        media_type = upload_result["media_type"]
        
        print(f"✅ Upload successful")
        print(f"   Job ID: {job_id}")
        print(f"   Media Type: {media_type}")
        
        # Poll for results
        print("   Waiting for analysis...")
        max_attempts = 30
        for attempt in range(max_attempts):
            time.sleep(2)
            
            result_response = requests.get(f"{BASE_URL}/result/{job_id}")
            if result_response.status_code == 200:
                result = result_response.json()
                analysis = json.loads(result["result"]) if isinstance(result["result"], str) else result["result"]
                
                agg = analysis.get("aggregated_analysis", {})
                print(f"\n✅ Analysis complete!")
                print(f"   Authenticity Score: {agg.get('aggregated_authenticity_score', 0)*100:.1f}%")
                print(f"   Risk Level: {agg.get('risk_level', 'Unknown')}")
                print(f"   Threat: {agg.get('threat_classification', 'Unknown')}")
                print(f"   Engines Analyzed: {agg.get('engines_analyzed', 0)}")
                
                return True
        
        print(f"⚠️  Analysis timeout after {max_attempts} attempts")
        return False
        
    except Exception as e:
        print(f"❌ Text analysis failed: {e}")
        return False
    finally:
        # Cleanup
        if filepath.exists():
            filepath.unlink()

def test_image_analysis():
    """Test image analysis (requires PIL)."""
    print_section("Testing Image Analysis (Image Forensics)")
    
    try:
        from PIL import Image
        import numpy as np
        
        # Create a simple test image
        test_dir = Path("test_files")
        test_dir.mkdir(exist_ok=True)
        
        img_array = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        img = Image.fromarray(img_array)
        filepath = test_dir / "test_image.jpg"
        img.save(filepath)
        
        with open(filepath, "rb") as f:
            files = {"file": ("test_image.jpg", f, "image/jpeg")}
            response = requests.post(f"{BASE_URL}/upload", files=files)
            response.raise_for_status()
        
        upload_result = response.json()
        job_id = upload_result["job_id"]
        
        print(f"✅ Upload successful")
        print(f"   Job ID: {job_id}")
        
        # Poll for results
        print("   Waiting for analysis...")
        max_attempts = 30
        for attempt in range(max_attempts):
            time.sleep(2)
            
            result_response = requests.get(f"{BASE_URL}/result/{job_id}")
            if result_response.status_code == 200:
                result = result_response.json()
                analysis = json.loads(result["result"]) if isinstance(result["result"], str) else result["result"]
                
                agg = analysis.get("aggregated_analysis", {})
                print(f"\n✅ Analysis complete!")
                print(f"   Authenticity Score: {agg.get('aggregated_authenticity_score', 0)*100:.1f}%")
                print(f"   Risk Level: {agg.get('risk_level', 'Unknown')}")
                
                # Cleanup
                filepath.unlink()
                return True
        
        print(f"⚠️  Analysis timeout")
        filepath.unlink()
        return False
        
    except ImportError:
        print("⚠️  PIL not available, skipping image test")
        return True
    except Exception as e:
        print(f"❌ Image analysis failed: {e}")
        return False

def run_all_tests():
    """Run all API tests."""
    print("\n" + "🛡️  TruthShield API Test Suite".center(60))
    print("="*60)
    
    results = {
        "Health Check": test_health(),
        "Metrics": test_metrics(),
        "Statistics": test_stats(),
        "Text Analysis": test_text_analysis(),
        "Image Analysis": test_image_analysis(),
    }
    
    # Summary
    print_section("Test Summary")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed")
        return 1

if __name__ == "__main__":
    try:
        exit_code = run_all_tests()
        sys.exit(exit_code)
    except KeyboardInterrupt:
        print("\n\n⚠️  Tests interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Test suite failed: {e}")
        sys.exit(1)
