# 👕 AI Virtual Try-On System

## 📌 Description
This project is an AI-based Virtual Try-On System that allows users to upload a person image and a clothing image and generate a realistic try-on result using deep learning.

## 🚀 Features
- Upload person image
- Upload clothing image
- AI-based cloth transfer
- Realistic output using Stable Diffusion

## 🛠️ Technologies Used
- Python
- FastAPI
- Diffusers (Stable Diffusion)
- Transformers (SegFormer)
- HTML, CSS, JavaScript

## ▶️ How to Run

### Backend
cd backend
pip install -r requirements.txt
uvicorn main:app --reload

### Frontend
Open index.html in browser

## 🔐 Environment Variables
Create `.env` file inside backend:
HF_TOKEN=your_token_here
