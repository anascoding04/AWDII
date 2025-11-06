# RAG Benchmarking Web App - Frontend

A modern React frontend for the RAG (Retrieval-Augmented Generation) benchmarking application. Built with Vite, React Router, and TailwindCSS.

## Features

- 🔐 **JWT Authentication**: Secure login and registration
- 📊 **Benchmark Management**: Create and manage RAG benchmarks
- 🤖 **Chat Interface**: Interactive chatbot with benchmark context
- 🎨 **Modern UI**: Clean, responsive design with TailwindCSS
- ⚡ **Fast Development**: Powered by Vite with HMR

## Tech Stack

- **React 18.2** - UI library
- **Vite 5.0** - Build tool and dev server
- **React Router v6** - Client-side routing
- **Axios** - HTTP client with interceptors
- **TailwindCSS** - Utility-first CSS
- **Context API** - State management

## Prerequisites

- Node.js 18+ and npm
- Backend API running on `http://localhost:8000`

## Installation

1. **Navigate to frontend directory**:
   ```bash
   cd frontend
   ```

2. **Install dependencies**:
   ```bash
   npm install
   ```

3. **Configure environment** (already created):
   ```env
   VITE_API_URL=http://localhost:8000
   ```

## Available Scripts

### Development

```bash
npm run dev
```
Starts the Vite dev server at `http://localhost:5173`

### Production Build

```bash
npm run build
```
Creates optimized production build in `dist/` folder

### Preview Production Build

```bash
npm run preview
```
Serves the production build locally for testing

### Lint

```bash
npm run lint
```
Runs ESLint to check code quality

## Project Structure

```
frontend/
├── public/              # Static assets
├── src/
│   ├── api/            # API layer
│   │   ├── axios.js    # Axios instance with interceptors
│   │   └── endpoints.js # API endpoint functions
│   ├── components/     # Reusable components
│   │   ├── BenchmarkCard.jsx
│   │   ├── Navbar.jsx
│   │   └── ProtectedRoute.jsx
│   ├── context/        # React Context
│   │   └── AuthContext.jsx
│   ├── pages/          # Page components
│   │   ├── BenchmarkDetail.jsx
│   │   ├── Chatbot.jsx
│   │   ├── Dashboard.jsx
│   │   ├── Login.jsx
│   │   └── Register.jsx
│   ├── styles/         # Global styles
│   │   └── index.css
│   ├── App.jsx         # Root component with routing
│   └── main.jsx        # Application entry point
├── .env                # Environment variables
├── .gitignore
├── index.html          # HTML template
├── package.json
├── postcss.config.js   # PostCSS configuration
├── tailwind.config.js  # Tailwind configuration
└── vite.config.js      # Vite configuration
```

## Usage

### Authentication Flow

1. **Register**: Navigate to `/register` to create an account
2. **Login**: Use `/login` to authenticate and receive JWT token
3. **Protected Routes**: Dashboard and chat require authentication

### Creating Benchmarks

1. Go to **Dashboard** (`/dashboard`)
2. Fill out the "Create New Benchmark" form:
   - Name your benchmark
   - Add a description
   - Provide RAG context text
3. Click **Create Benchmark**

### Running Benchmark Tests

1. Click on a benchmark card to view details
2. In the "Create New Run" section:
   - Enter a query
   - Specify temperature (0.0-1.0)
3. Click **Run Test** (backend will process)

### Using the Chatbot

1. Navigate to **Chat** (`/chat`)
2. Select a benchmark from the dropdown
3. Type your message and click **Send**
4. View AI responses with source context

## API Integration

The frontend communicates with the FastAPI backend at `http://localhost:8000`:

- **POST** `/auth/register` - User registration
- **POST** `/auth/login` - User authentication
- **GET** `/benchmarks/` - List all benchmarks
- **POST** `/benchmarks/` - Create new benchmark
- **GET** `/benchmarks/{id}` - Get benchmark details
- **POST** `/benchmarks/{id}/runs` - Create benchmark run
- **POST** `/chat/query` - Send chat message

JWT tokens are automatically attached to requests via Axios interceptors.

## Deployment to Plesk

### Build for Production

```bash
npm run build
```

### Upload to Plesk

1. Connect via **FTP** or **File Manager**
2. Navigate to your domain's `httpdocs/` directory
3. Upload contents of `dist/` folder
4. Ensure `.env` points to production API URL

### Update Environment Variables

Create `.env.production`:
```env
VITE_API_URL=https://your-domain.com/api
```

Rebuild with:
```bash
npm run build
```

### Configure Backend Proxy (Optional)

In Plesk, set up Apache/Nginx proxy:
- Route `/api/*` to backend server
- This avoids CORS issues in production

## Development Tips

### Hot Module Replacement (HMR)

Vite provides instant HMR - changes reflect immediately without full page reload.

### Protected Routes

Routes wrapped in `<ProtectedRoute>` component automatically redirect to `/login` if user is not authenticated.

### Token Management

- JWT tokens stored in `localStorage` as `access_token`
- Tokens expire in 60 minutes
- 401 responses trigger automatic logout and redirect

### Styling with Tailwind

Use Tailwind utility classes:
```jsx
<button className="btn-primary">
  Click Me
</button>
```

Custom styles defined in `src/styles/index.css`.

## Troubleshooting

### Cannot connect to backend

- Ensure backend is running on `http://localhost:8000`
- Check `VITE_API_URL` in `.env`
- Verify CORS is enabled in backend

### Login fails with 401

- Check credentials are correct
- Ensure backend database is connected
- Verify JWT secret is configured in backend

### Build errors

```bash
rm -rf node_modules package-lock.json
npm install
npm run build
```

## License

This project is part of the RAG Benchmarking Web App.
