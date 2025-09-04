#!/usr/bin/env python3
"""
Simple test script to verify the fixed application works
"""
import sys
import os

def test_imports():
    """Test if all required imports work"""
    print("🧪 Testing imports...")
    
    try:
        import torch
        print("✅ torch imported successfully")
    except ImportError as e:
        print(f"❌ torch import failed: {e}")
        return False
    
    try:
        import gradio as gr
        print("✅ gradio imported successfully")
    except ImportError as e:
        print(f"❌ gradio import failed: {e}")
        return False
    
    try:
        import numpy as np
        print("✅ numpy imported successfully")
    except ImportError as e:
        print(f"❌ numpy import failed: {e}")
        return False
    
    try:
        import trimesh
        print("✅ trimesh imported successfully")
    except ImportError as e:
        print(f"❌ trimesh import failed: {e}")
        return False
    
    try:
        import mcubes
        print("✅ mcubes imported successfully")
    except ImportError as e:
        print(f"❌ mcubes import failed: {e}")
        return False
    
    try:
        import imageio
        print("✅ imageio imported successfully")
    except ImportError as e:
        print(f"❌ imageio import failed: {e}")
        return False
    
    try:
        from PIL import Image
        print("✅ PIL imported successfully")
    except ImportError as e:
        print(f"❌ PIL import failed: {e}")
        return False
    
    try:
        from transformers import AutoModel, AutoConfig
        print("✅ transformers imported successfully")
    except ImportError as e:
        print(f"❌ transformers import failed: {e}")
        return False
    
    try:
        from rembg import remove, new_session
        print("✅ rembg imported successfully")
    except ImportError as e:
        print(f"❌ rembg import failed: {e}")
        return False
    
    try:
        import cv2
        print("✅ cv2 imported successfully")
    except ImportError as e:
        print(f"❌ cv2 import failed: {e}")
        return False
    
    return True

def test_renderer():
    """Test if the renderer module works"""
    print("\n🧪 Testing renderer module...")
    
    try:
        from renderer import create_synthesizer, Renderer
        print("✅ renderer module imported successfully")
        
        # Test creating a renderer
        import torch
        device = torch.device('cpu')
        renderer = Renderer(device)
        print("✅ Renderer created successfully")
        
        # Test creating a synthesizer
        class DummyModel:
            pass
        
        dummy_model = DummyModel()
        synthesizer = create_synthesizer(dummy_model, device)
        print("✅ Synthesizer created successfully")
        
        return True
    except Exception as e:
        print(f"❌ renderer test failed: {e}")
        return False

def test_app_import():
    """Test if the fixed app can be imported"""
    print("\n🧪 Testing app import...")
    
    try:
        # Import the fixed app
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import app_fixed
        print("✅ app_fixed imported successfully")
        return True
    except Exception as e:
        print(f"❌ app_fixed import failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Starting application tests...\n")
    
    tests = [
        ("Import Tests", test_imports),
        ("Renderer Tests", test_renderer),
        ("App Import Tests", test_app_import),
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"Running {test_name}")
        print('='*50)
        
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    print(f"\n{'='*50}")
    print("TEST RESULTS SUMMARY")
    print('='*50)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The application should work correctly.")
        return 0
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())