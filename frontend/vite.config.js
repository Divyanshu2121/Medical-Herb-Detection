import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
export default defineConfig({ plugins:[react()], server:{port:5173, host:'0.0.0.0', proxy:{'/api':'http://localhost:8000','/media':'http://localhost:8000','/samples':'http://localhost:8000'}} })
