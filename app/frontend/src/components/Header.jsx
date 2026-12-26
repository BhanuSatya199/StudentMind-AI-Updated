import React from 'react';
import { GraduationCap } from 'lucide-react';

export default function Header({ health }) {
  const apiConnected = health !== null;
  const modelLoaded = Boolean(health && health.model_loaded);
  const modelName = (health && health.model_name) || 'Unavailable';

  const statusText = !apiConnected
    ? 'ML API Disconnected'
    : modelLoaded
    ? `ML API Connected · Model: ${modelName}`
    : 'ML API Connected · Model Unavailable';

  const dotClass = !apiConnected ? 'err' : modelLoaded ? 'ok' : 'warn';

  return (
    <header className="app-header">
      <div className="brand-wrap">
        <div className="brand-mark" aria-hidden="true">
          <GraduationCap size={21} />
        </div>
        <div>
          <h1 className="brand-title">StudentMind AI</h1>
          <p className="brand-subtitle">AI-Powered Student Learning Analysis</p>
        </div>
      </div>

      <div className="conn-status" aria-live="polite">
        <span className={`conn-dot ${dotClass}`} />
        <span>{statusText}</span>
      </div>
    </header>
  );
}
