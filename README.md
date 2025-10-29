# Image Analysis App

A web app that analyzes images to extract text, generate captions, provide explanations, and convert results to audio.

## Prerequisites
- Python 3.8+
- Tesseract OCR (install via `sudo apt install tesseract-ocr` on Linux or equivalent for your OS)
- VS Code
- Google Chrome (for testing)

## How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/image-analysis-app.git
   cd image-analysis-app
   ```

2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   ```

3. **Install the dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   python app.py
   ```

5. **Open your browser and navigate to `http://127.0.0.1:5001`**

## Project Structure

- `app.py`: The main Flask application file.
- `requirements.txt`: A list of the Python dependencies.
- `static/`: Contains the static files (CSS, JavaScript, and uploaded images).
- `templates/`: Contains the HTML templates.
- `README.md`: This file.

## To-Do

- [ ] Add caching to speed up the analysis of repeated images.
- [ ] Improve the error handling to provide more specific feedback to the user.
- [ ] Enhance the frontend to provide a more interactive experience.
