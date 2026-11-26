# StudySnap AI: AI-Based Smart Lecture Notes Generator

StudySnap AI is a source-grounded academic study workspace that transcribes lecture audio, extracts प्रीवियस इयर क्वेश्चन्स (PYQ) intelligence, and provides an interactive chatbot with verifiable page-specific citations.

---

## 1. Project Directory Structure

```
studysnap-ai/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── dependencies.py      # Auth, db dependency helpers
│   │   │   └── v1/
│   │   │       ├── health.py        # Status & handshake routes
│   │   │       ├── notebooks.py     # Mock notebooks CRUD
│   │   │       ├── sources.py       # Mock files uploads & lists
│   │   │       └── chat.py          # Session handling & mock RAG chatbot
│   │   ├── core/
│   │   │   ├── config.py            # Pydantic Settings
│   │   │   └── database.py          # DB session & connection setup
│   │   ├── models/                  # Declarative SQLAlchemy models
│   │   │   ├── __init__.py
│   │   │   ├── user.py
│   │   │   ├── notebook.py
│   │   │   ├── source.py
│   │   │   └── chat.py
│   │   ├── schemas/                 # Pydantic validation schemas
│   │   │   ├── notebook.py
│   │   │   ├── source.py
│   │   │   └── chat.py
│   │   └── services/                # Core service abstractions
│   │       ├── ai_provider.py       # Isolated LLM providers
│   │       └── rag.py               # Document splits & retrieval skeleton
│   ├── Dockerfile                   # Python container configuration
│   ├── main.py                      # App main launcher wrapper
│   └── requirements.txt             # Python libraries
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── globals.css          # Tailwind imports
│   │   │   ├── layout.tsx           # Global routing shell
│   │   │   └── page.tsx             # Three-pane Workspace dashboard UI
│   ├── Dockerfile                   # Node Alpine dev container configuration
│   ├── package.json
│   └── tailwind.config.ts
├── docs/
│   └── architecture_blueprint.md    # Approved technical specification
├── docker-compose.yml               # Container configurations (db, backend, frontend)
└── .env.example                     # Environment settings template
```

---

## 2. Technology Stack & Dependencies

*   **Frontend**: Next.js 14 (App Router), React, TypeScript, Tailwind CSS.
*   **Backend**: FastAPI, Uvicorn, SQLModel/SQLAlchemy, Pydantic v2.
*   **Database (Future)**: PostgreSQL with `pgvector` extension.

---

## 3. Running the Application

### Option A: Using Docker Compose (Recommended)
This runs the database container (equipped with `pgvector`), backend API service, and Next.js frontend application together automatically:

1.  Copy the example environment settings template:
    ```bash
    copy .env.example .env
    ```
2.  Start the services:
    ```bash
    docker-compose up --build
    ```
3.  Access the applications:
    *   **Frontend Workspace**: `http://localhost:3000`
    *   **Backend Swagger Docs**: `http://localhost:8000/docs`

### Option B: Local Running (For Development)

#### 1. Running Backend Locally
1.  Navigate into the backend directory:
    ```bash
    cd backend
    ```
2.  Set up a Python virtual environment:
    ```bash
    python -m venv .venv
    .venv\Scripts\activate
    ```
3.  Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```
4.  Launch the FastAPI server:
    ```bash
    python main.py
    ```
    The server starts at `http://127.0.0.1:8000`.

#### 2. Running Frontend Locally
1.  Navigate into the frontend directory:
    ```bash
    cd frontend
    ```
2.  Install the NPM packages:
    ```bash
    npm install
    ```
3.  Start the development server:
    ```bash
    npm run dev
    ```
    Open `http://localhost:3000` in your web browser.

---

## 4. How the Frontend Communicates with the Backend

*   The frontend uses standard asynchronous `fetch` calls to request data from the API router base: `http://localhost:8000/api/v1`.
*   A backend connectivity indicator is present on the top-right header, displaying green `Connected` when the server is reachable and red `Disconnected` on failure.
*   All endpoints handle inputs and responses mapped to standard Pydantic models.

---

## 5. Mocked Services & Extensions (Phase 1 Baseline)

Currently, external AI APIs and SQL transactions are bypassed to ensure front-to-back connectivity:
1.  **AI Providers (`MockLLMProvider`)**: Simulated responses avoid triggering API charges.
2.  **RAG Splitter (`DocumentChunker`)**: The text splitter runs in-memory placeholders.
3.  **Local Memory Store**: Chat messages, notebooks, and source uploads are stored in local variables on the backend process and will persist as long as the backend server is running.
4.  **Database Connection**: By default, the backend falls back to an in-memory or file-based local SQLite database if no active Postgres instance is defined in `.env`.

---

## 6. Real Authentication Integration Plan

*   **Teammate Auth Module Integration**:
    The authentication system developed by your team member will inject user state before loading the StudySnap dashboard.
*   **Decoupled Handler**:
    All backend APIs retrieve current credentials using `get_current_user` in `backend/app/api/dependencies.py`.
    To integrate the real auth system later, simply update that function to decode JWT bearer tokens or session cookies instead of returning the mock `dev-user-1234` student record.
*   **Access Control**:
    Every database query filters resources using `user_id = current_user.id` to enforce strict workspace boundaries.
