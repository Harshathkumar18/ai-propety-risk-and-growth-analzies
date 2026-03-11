
import os
import sys
import streamlit.web.cli as stcli

def main():
    # Point to the premium app file in the same directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    app_path = os.path.join(current_dir, "app_premium.py")
    
    # Configure Streamlit to run - using 8502 to avoid conflict with the default 8501
    sys.argv = [
        "streamlit",
        "run",
        app_path,
        "--server.port=8502",
        "--server.address=localhost"
    ]
    
    # Start Streamlit
    sys.exit(stcli.main())

if __name__ == "__main__":
    main()
