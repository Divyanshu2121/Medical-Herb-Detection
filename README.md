<div align="center">

# 🌿 HerbVision AI
### AI-Powered Medicinal Plant Detection Platform

<p align="center">
An intelligent Computer Vision platform that identifies medicinal plants from leaf images using Deep Learning and Machine Learning.
</p>

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi)
![Next.js](https://img.shields.io/badge/Next.js-black?logo=next.js)
![React](https://img.shields.io/badge/React-61DAFB?logo=react)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript)
![TailwindCSS](https://img.shields.io/badge/TailwindCSS-38BDF8?logo=tailwind-css)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-336791?logo=postgresql)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker)
![AWS](https://img.shields.io/badge/AWS-232F3E?logo=amazonaws)
![License](https://img.shields.io/badge/License-MIT-green)

</p>

---

### 🚀 Identify Medicinal Plants in Seconds Using Artificial Intelligence

**Computer Vision • Deep Learning • Explainable AI • Modern Web Platform**

</div>

---

# 📖 Overview

HerbVision AI is a production-ready AI platform that identifies medicinal plants from leaf images using Computer Vision and Machine Learning.

Users can upload a plant image and instantly receive:

- 🌿 Plant Name
- 🔬 Scientific Name
- 📊 AI Confidence Score
- 💊 Medicinal Uses
- ⚠️ Toxicity Information
- 🌎 Geographic Distribution
- 🧬 Plant Family
- 📚 Botanical Description
- 📈 AI Explanation (Grad-CAM)
- 📄 Downloadable Reports

The project demonstrates a complete end-to-end AI pipeline including image preprocessing, model inference, backend APIs, modern frontend development, analytics, and cloud deployment.

---

# ✨ Features

## 🤖 Artificial Intelligence

- Deep Learning Image Classification
- Medicinal Plant Recognition
- Leaf Segmentation
- Image Enhancement
- Confidence Prediction
- Explainable AI (Grad-CAM)
- Similar Plant Recommendation

---

## 🌿 Plant Information

- Common Name
- Scientific Name
- Botanical Family
- Medicinal Uses
- Chemical Constituents
- Traditional Uses
- Dosage Information
- Toxicity Warnings
- Side Effects
- Habitat Information

---

## 📷 Image Processing

- Drag & Drop Upload
- Camera Capture
- Image Cropping
- Background Removal
- Image Enhancement
- Image Compression
- Multiple Image Upload

---

## 📊 Dashboard

- Prediction History
- Saved Collections
- Favorite Plants
- Analytics Dashboard
- Usage Statistics
- Export Reports

---

## 🔐 Authentication

- Google Login
- GitHub Login
- Email Authentication
- JWT Security
- Role-Based Access Control

---

## 📈 Analytics

- Prediction Trends
- Most Identified Plants
- Confidence Distribution
- User Activity
- AI Accuracy Dashboard

---

# 🏗 System Architecture

```text
                    User
                      │
                      ▼
             Next.js Frontend
                      │
          REST API (FastAPI)
                      │
        Image Preprocessing
                      │
         Deep Learning Model
                      │
      PostgreSQL + AWS S3 Storage
                      │
             AI Prediction
                      │
          Dashboard & Reports
```

---

# 🛠 Technology Stack

| Category | Technologies |
|----------|--------------|
| Frontend | Next.js, React, TypeScript, Tailwind CSS |
| Backend | FastAPI, Python |
| AI/ML | PyTorch, OpenCV, Scikit-Learn |
| Database | PostgreSQL |
| Storage | AWS S3 |
| Authentication | JWT, Google OAuth |
| Deployment | Docker, Vercel, Railway |
| DevOps | GitHub Actions |

---

# 📂 Project Structure

```
HerbVision-AI/

frontend/
│
├── app/
├── components/
├── hooks/
├── lib/
├── services/
├── public/
└── styles/

backend/
│
├── api/
├── models/
├── services/
├── database/
├── auth/
├── utils/
└── main.py

ml/
│
├── dataset/
├── preprocessing/
├── training/
├── inference/
├── models/
└── notebooks/

docs/

docker/

tests/

README.md
```

---

# 🧠 Machine Learning Pipeline

```
Leaf Image
     │
     ▼
Image Cleaning
     │
     ▼
Data Augmentation
     │
     ▼
Feature Extraction
     │
     ▼
Deep Learning Model
     │
     ▼
Prediction
     │
     ▼
Explainable AI
     │
     ▼
User Dashboard
```

---

# 📸 Screenshots

## Landing Page

<img src="docs/screenshots/landing-page.png" width="100%">

---

## AI Detection

<img src="docs/screenshots/upload-page.png" width="100%">

---

## Prediction Result

<img src="docs/screenshots/result-page.png" width="100%">

---

## Dashboard

<img src="docs/screenshots/dashboard.png" width="100%">

---

## Mobile View

<img src="docs/screenshots/mobile.png" width="40%">

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/Divyanshu2121/HerbVision-AI.git

cd HerbVision-AI
```

---

## Backend

```bash
cd backend

python -m venv venv

source venv/bin/activate

pip install -r requirements.txt

uvicorn main:app --reload
```

---

## Frontend

```bash
cd frontend

npm install

npm run dev
```

---

# ⚙ Environment Variables

Create a `.env` file.

```env
DATABASE_URL=

JWT_SECRET=

AWS_ACCESS_KEY=

AWS_SECRET_KEY=

OPENAI_API_KEY=

MODEL_PATH=

REDIS_URL=
```

---

# 📊 API Endpoints

| Method | Endpoint | Description |
|----------|----------------------|----------------|
| POST | /predict | Predict Plant |
| GET | /history | Prediction History |
| GET | /plants | Plant Database |
| POST | /login | User Login |
| POST | /register | User Registration |
| GET | /profile | User Profile |

---

# 🔒 Security

- JWT Authentication
- HTTPS
- Password Hashing
- Input Validation
- Rate Limiting
- Secure File Upload
- SQL Injection Protection
- Role-Based Access

---

# ⚡ Performance

- Lazy Loading
- Image Optimization
- Redis Cache
- Docker Deployment
- Async APIs
- CDN Support
- Compression
- Code Splitting

---

# 🧪 Testing

```bash
pytest

npm test
```

---

# 📈 Future Roadmap

- Mobile Application
- Offline Detection
- Voice Search
- OCR Support
- LLM Integration
- AI Chatbot
- Multi-language Support
- Plant Disease Detection
- Recommendation Engine

---

# 🤝 Contributing

Contributions are welcome!

1. Fork the repository

2. Create your feature branch

3. Commit your changes

4. Push to your branch

5. Open a Pull Request

---

# 📄 License

This project is licensed under the MIT License.

---

# 👨‍💻 Author

**Divyanshu Sharma**

📧 Email: sharmadivyanshu015@gmail.com

💼 LinkedIn:
https://linkedin.com/in/divyanshu-sharma

💻 GitHub:
https://github.com/Divyanshu2121

---

# ⭐ Support

If you like this project,

⭐ Star the repository

🍴 Fork the project

📢 Share it with others

---

<div align="center">

### 🌿 Built with ❤️ using Artificial Intelligence, Computer Vision & Modern Web Technologies

**Making medicinal plant identification accessible through AI.**

</div>
