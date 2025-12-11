@echo off
echo ========================================
echo  AI Image Enhancement System
echo  Streamlit Frontend
echo ========================================
echo.

echo Starting Streamlit application...
echo.
echo The app will open in your browser at:
echo http://localhost:8501
echo.
echo Press Ctrl+C to stop the application
echo.

cd "%~dp0"
streamlit run streamlit_app/Home.py

pause
