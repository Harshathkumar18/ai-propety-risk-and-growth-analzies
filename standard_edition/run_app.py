
import os
import sys
import streamlit.web.cli as stcli

def resolve_path(path):
    """Get absolute path to resource, works for dev and for PyInstaller"""
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")

    return os.path.join(base_path, path)

def main():
    # Point to the main app file in the same directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(current_dir, "app.py")
    
    # Configure Streamlit to run internaly
    sys.argv = [
        "streamlit",
        "run",
        app_path,
        "--global.developmentMode=false",
    ]
    
    # Start Streamlit
    sys.exit(stcli.main())

if __name__ == "__main__":
    main()
