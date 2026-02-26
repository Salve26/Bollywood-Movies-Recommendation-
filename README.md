# 🎬 Advanced Bollywood Movie Recommender

A sophisticated movie recommendation system built with machine learning and Streamlit, offering multiple recommendation techniques for Bollywood movies.

## 🚀 Quick Setup

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Configure Google Drive Model Link
1. Upload your `model.pkl` file to Google Drive
2. Make the file publicly accessible (Anyone with the link can view)
3. Get the file ID from the sharing link:
   - Original link: `https://drive.google.com/file/d/YOUR_FILE_ID_HERE/view?usp=sharing`
   - File ID: `YOUR_FILE_ID_HERE`
4. Update the `GOOGLE_DRIVE_FILE_ID` in `app.py`:
   ```python
   GOOGLE_DRIVE_FILE_ID = "YOUR_ACTUAL_FILE_ID_HERE"
   ```

### Step 3: Run the Application
```bash
streamlit run app.py
```

The app will automatically download the model from Google Drive on first run.

## ✨ Features

- **Content-Based Filtering**: Recommendations based on movie features
- **Popularity-Weighted**: Combines similarity with movie ratings  
- **Genre-Based**: Find movies by preferred genres
- **Director-Based**: Movies by your favorite directors
- **Hybrid**: Combines multiple approaches for best results
- **Interactive Sliders**: Minimum rating and number of recommendations
- **Movie Posters**: Integration with OMDb API

## 🌐 Live Demo

You can find the Web App here: https://bollywood-movie-recommender.streamlit.app/

## 📊 Technical Details

- **Dataset**: 7,200+ Bollywood movies
- **ML Algorithm**: Content-based filtering with cosine similarity
- **Features**: 5,000-dimensional vectors using CountVectorizer
- **Model Size**: ~680MB (downloaded from Google Drive)

---
⭐ **Star this repository if you found it helpful!** ⭐
