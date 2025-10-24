#!/usr/bin/env python3
"""
Cineoo Movie Generator Startup Script
Runs both the Flask backend and serves the frontend
"""

import os
import sys
import subprocess
import threading
import time
import webbrowser
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import flask
        import torch
        print("✅ Core dependencies found")
        return True
    except ImportError as e:
        print(f"❌ Missing dependencies: {e}")
        print("Please install requirements: pip install -r requirements.txt")
        return False

def check_cuda():
    """Check CUDA availability"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")
            return True
        else:
            print("⚠️  CUDA not available, using CPU (slower)")
            return False
    except:
        print("⚠️  Could not check CUDA status")
        return False

def run_backend():
    """Run the Flask backend server"""
    print("🚀 Starting Flask backend server...")
    try:
        from movie_generator_backend import app
        app.run(host='0.0.0.0', port=5000, debug=False)
    except Exception as e:
        print(f"❌ Backend error: {e}")

def run_frontend():
    """Run a simple HTTP server for the frontend"""
    print("🌐 Starting frontend server...")
    try:
        import http.server
        import socketserver
        from pathlib import Path
        
        # Change to the directory containing the HTML file
        os.chdir(Path(__file__).parent)
        
        PORT = 8000
        Handler = http.server.SimpleHTTPRequestHandler
        
        with socketserver.TCPServer(("", PORT), Handler) as httpd:
            print(f"Frontend server running at http://localhost:{PORT}")
            httpd.serve_forever()
    except Exception as e:
        print(f"❌ Frontend error: {e}")

def main():
    """Main startup function"""
    print("🎬 Cineoo Movie Generator")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Check CUDA
    check_cuda()
    
    print("\n🔄 Starting servers...")
    
    # Start backend in a separate thread
    backend_thread = threading.Thread(target=run_backend, daemon=True)
    backend_thread.start()
    
    # Wait a moment for backend to start
    time.sleep(2)
    
    # Start frontend
    try:
        print("\n🎬 Cineoo Movie Generator is ready!")
        print("📱 Open your browser and go to: http://localhost:8000")
        print("🔧 Backend API running on: http://localhost:5000")
        print("\nPress Ctrl+C to stop the servers")
        
        # Try to open browser automatically
        try:
            webbrowser.open('http://localhost:8000')
        except:
            pass
        
        # Run frontend (this will block)
        run_frontend()
        
    except KeyboardInterrupt:
        print("\n👋 Shutting down Cineoo Movie Generator...")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
