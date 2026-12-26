import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/health': 'http://127.0.0.1:8000',
      '/predict': 'http://127.0.0.1:8000',
      '/model-info': 'http://127.0.0.1:8000',
      '/model-metrics': 'http://127.0.0.1:8000',
      '/sample-scenarios': 'http://127.0.0.1:8000',
      '/figures': 'http://127.0.0.1:8000',
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
});
