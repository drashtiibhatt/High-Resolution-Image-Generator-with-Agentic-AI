# 🚀 How to Run the Streamlit App

## ✅ Issues Fixed

1. **CORS Configuration** - Fixed conflict in `.streamlit/config.toml`
2. **Empty Folders** - Added README files to `assets/` and `components/`

---

## 🎯 Quick Start (3 Steps)

### Step 1: Open Command Prompt
Press `Windows + R`, type `cmd`, press Enter

### Step 2: Navigate to Project
```bash
cd "C:\Users\DUBHA\OneDrive\Desktop\SGP 7"
```

### Step 3: Run Streamlit
```bash
python -m streamlit run streamlit_app/Home.py
```

---

## 💡 What Should Happen

You should see output like this:
```
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://192.168.x.x:8501
```

Your browser will automatically open to `http://localhost:8501`

---

## 🔧 Alternative Methods

### Method A: Using the Batch File
Double-click: `run_streamlit.bat`

### Method B: Using Streamlit Command Directly
```bash
streamlit run streamlit_app/Home.py
```

### Method C: Specify Port Manually
```bash
python -m streamlit run streamlit_app/Home.py --server.port 8501
```

---

## ❌ Troubleshooting

### Problem 1: "Port 8501 is already in use"

**Solution A**: Kill the existing process
```bash
# Find process using port 8501
netstat -ano | findstr :8501

# Kill the process (replace PID with actual number)
taskkill /PID <PID> /F
```

**Solution B**: Use a different port
```bash
python -m streamlit run streamlit_app/Home.py --server.port 8502
```
Then open: `http://localhost:8502`

---

### Problem 2: Browser doesn't open automatically

**Solution**: Manually open your browser and go to:
```
http://localhost:8501
```

---

### Problem 3: "Module not found" errors

**Solution**: Reinstall dependencies
```bash
pip install -r requirements.txt
```

---

### Problem 4: App loads but shows blank page

**Solutions**:
1. Clear browser cache (Ctrl + Shift + Delete)
2. Try a different browser (Chrome, Firefox, Edge)
3. Check console for errors (F12 in browser)
4. Restart the app (Ctrl + C, then run again)

---

### Problem 5: Import errors from src modules

**Solution**: Make sure you're in the project root directory
```bash
cd "C:\Users\DUBHA\OneDrive\Desktop\SGP 7"
# NOT inside streamlit_app folder!
```

---

## ✅ Verification Steps

Once the app loads, verify these:

1. **Home Page Loads**
   - You see the landing page with gradients
   - Navigation sidebar on the left

2. **Can Navigate**
   - Click different pages in sidebar
   - Each page loads without errors

3. **Can Upload Image**
   - Go to "Enhance Image" page
   - Upload a test image
   - See image preview

4. **Basic Functionality**
   - Try selecting different domains
   - Check if buttons are clickable

---

## 🛑 How to Stop the App

In the command prompt window, press:
```
Ctrl + C
```

Or simply close the command prompt window.

---

## 📝 Common Commands

```bash
# Start app
python -m streamlit run streamlit_app/Home.py

# Start with specific port
python -m streamlit run streamlit_app/Home.py --server.port 8502

# Start in headless mode (no browser auto-open)
python -m streamlit run streamlit_app/Home.py --server.headless true

# Check Streamlit version
python -m streamlit --version

# Clear Streamlit cache
streamlit cache clear
```

---

## 🎨 Customization

### Change Theme Colors
Edit: `.streamlit/config.toml`

```toml
[theme]
primaryColor = "#2563EB"  # Change this to your color
```

### Change Port
Edit: `.streamlit/config.toml`

```toml
[server]
port = 8501  # Change to 8502, 8503, etc.
```

---

## 📊 Expected Behavior

### On Startup:
- Command window shows Streamlit logs
- Browser opens automatically
- App loads within 2-5 seconds

### On Home Page:
- Modern landing page with gradient cards
- Sidebar with navigation
- Domain selection cards
- System statistics

### On Image Upload:
- File uploader with drag & drop
- Image preview
- Processing button
- Status updates during processing

---

## ✨ Quick Test

Try this quick test to verify everything works:

1. **Run the app**
2. **Click "Enhance Image"** in sidebar
3. **Upload any image** (JPG, PNG)
4. **Select domain** (try "art")
5. **Click "Enhance Image"** button

If you see processing status and results → **Everything is working!** ✅

---

## 🆘 Still Having Issues?

1. Check you're in the correct directory
2. Verify all dependencies are installed: `pip list | findstr streamlit`
3. Try restarting your computer
4. Check if antivirus is blocking
5. Try running as Administrator

---

## 📞 Error Messages

If you see specific errors, check these:

| Error | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'streamlit'` | Run: `pip install streamlit` |
| `ModuleNotFoundError: No module named 'src'` | Run from project root |
| `Address already in use` | Kill process or use different port |
| `Permission denied` | Run as Administrator |
| `Import error` | Reinstall requirements.txt |

---

## ✅ Success Indicators

You'll know it's working when:
- ✅ Browser opens automatically
- ✅ You see the home page with colored cards
- ✅ Sidebar navigation works
- ✅ No errors in console
- ✅ Can upload images
- ✅ Processing works

---

**That's it! You're ready to use the app!** 🎉

For more details, see `STREAMLIT_QUICKSTART.md`
