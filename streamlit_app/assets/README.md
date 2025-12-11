# Assets Folder

This folder contains static assets for the Streamlit application.

## Contents

- Images
- Icons
- Logos
- Other static files

## Usage

Place your static assets here and reference them in your Streamlit app:

```python
from PIL import Image
image = Image.open('streamlit_app/assets/logo.png')
st.image(image)
```
