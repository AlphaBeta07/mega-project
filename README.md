# NotesPathv 📚✨

Welcome to **NotesPathv**! A smart, modern repository for engineering notes where students can share, discover, and learn with peers from their college. It goes beyond file sharing by offering **AI-powered Lecture Note generation** using Groq's high-speed Whisper and LLaMA 3 models.

---

## 🚀 Features

- **Beautiful Landing & Dashboard:** A modern, glassmorphism-inspired UI with smooth animations (Framer Motion).
- **Authentication:** Secure sign-up, sign-in, and session management using **Supabase Auth**.
- **Discover & Filter:** Powerful search and filter functions allowing students to find notes by Branch, Module, or Semester.
- **Upload Materials:** Upload engineering PDFs, Docs, and notes instantly to Supabase Storage.
- **AI Notes Generator (Lecture → Notes AI):**
  - **Live Recording:** Record ambient lectures directly from your microphone.
  - **Audio Uploads:** Upload pre-recorded lectures (MP3, WAV, M4A).
  - **Auto-Transcription:** Blazing fast transcription using Groq's `whisper-large-v3`.
  - **Smart Summarization:** Automatic, beautifully formatted structural notes via `llama-3.1-8b-instant`.
  - **Chat with Context:** Ask follow-up questions to your AI study assistant about the generated content.
  - **Export to PDF:** Download AI-generated notes with the click of a button.

---

## 🛠 Tech Stack

### Frontend Architecture
- **Framework:** [React 18](https://react.dev/) + [Vite](https://vitejs.dev/)
- **Styling:** [Tailwind CSS](https://tailwindcss.com/)
- **UI Components:** [shadcn/ui](https://ui.shadcn.com/) (accessible, customizable components)
- **Animations:** [framer-motion](https://www.framer.com/motion/)
- **Icons:** [lucide-react](https://lucide.dev/)

### Backend Architecture
- **Database & Auth & Storage:** [Supabase](https://supabase.com/)
- **Machine Learning API:** [FastAPI](https://fastapi.tiangolo.com/) (Python)
- **AI Inference:** [Groq API](https://groq.com/) (Fastest open-source model inference)
  - *Audio Transcription:* Whisper Large V3
  - *LLM / Generation:* LLaMA 3 & LLaMA 3.3

---

## ⚙️ Getting Started

### Prerequisites
- [Node.js](https://nodejs.org/) (v18+ recommended)
- [Python](https://www.python.org/) 3.10+
- A [Supabase](https://supabase.com/) Project account
- A [GroqCloud](https://console.groq.com/) API account

---

### 1. Supabase Setup

1. Create a new project on your [Supabase Dashboard](https://supabase.com/dashboard/).
2. Navigate to the **SQL Editor**, and execute the `SCHEMA.sql` file (and `UPDATE_SCHEMA.sql` if applicable) to provision your tables and security policies.
3. Ensure you have created a storage bucket named `materials` in your Supabase Storage dashboard. (Mark it as public if required by your RLS policies).
4. Go to **Project Settings > API** and copy the `Project URL` and `anon` public key to input into your `.env` file.

---

### 2. Environment Variables

Create a file named `.env` in your root directory based on the `.env.example` layout (or just copy-paste the snippet below and replace with your keys):

```env
# Frontend Constants (Supabase)
VITE_SUPABASE_URL=your_supabase_project_url
VITE_SUPABASE_ANON_KEY=your_supabase_anon_key

# Backend Constants (AI)
GROQ_API_KEY=your_groq_api_key
```

---

### 3. Installation & Running Locally

#### Frontend (React / Vite)
Open your terminal inside the root project directory:
```bash
# 1. Install dependencies
npm install

# 2. Start the development server
npm run dev
```
Your frontend should now be running at [http://localhost:5173](http://localhost:5173).

#### Backend (Python / FastAPI)
Open a separate terminal window and navigate to the `backend` folder:
```bash
# 1. Change to backend directory
cd backend

# 2. Create a virtual environment (optional but recommended)
python -m venv venv

# 3. Activate the virtual environment
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# 4. Install requirements
pip install -r requirements.txt

# 5. Start the FastAPI server
uvicorn main:app --reload --port 8000
```
Your FastAPI backend should now be listening at `http://localhost:8000`. Test it by hitting `http://localhost:8000/docs` to see the generated Swagger UI setup.

---

## 🤝 Contributing
Contributions are always welcome! Feel free to file issues or open pull requests to help improve NotesPathv.

## 📝 License
This project is licensed under the MIT License. See the `LICENSE` file for details.

---
> Made with ❤️ by **Anish Landage** 
