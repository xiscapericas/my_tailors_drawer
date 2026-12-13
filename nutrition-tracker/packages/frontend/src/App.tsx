import { NavLink, Route, Routes } from 'react-router-dom';
import { WELLNESS_DISCLAIMER } from '@nutrition/shared';
import { DayPage } from './pages/DayPage';
import { GoalsPage } from './pages/GoalsPage';
import { HistoryPage } from './pages/HistoryPage';
import { UploadPage } from './pages/UploadPage';

export function App() {
  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span>Personal wellness</span>
          Nutrition Tracker
        </div>
        <nav className="nav">
          <NavLink to="/" end>
            Today
          </NavLink>
          <NavLink to="/upload">Scan</NavLink>
          <NavLink to="/history">History</NavLink>
          <NavLink to="/goals">Goals</NavLink>
        </nav>
      </header>

      <Routes>
        <Route path="/" element={<DayPage />} />
        <Route path="/day/:date" element={<DayPage />} />
        <Route path="/upload" element={<UploadPage />} />
        <Route path="/history" element={<HistoryPage />} />
        <Route path="/goals" element={<GoalsPage />} />
      </Routes>

      <p className="disclaimer">{WELLNESS_DISCLAIMER}</p>
    </div>
  );
}
