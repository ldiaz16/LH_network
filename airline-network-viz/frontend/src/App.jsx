import { useState } from 'react'
import { BrowserRouter, Routes, Route, NavLink } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import {
  Map,
  BarChart3,
  Plane,
  Lightbulb,
  DollarSign,
  Building2,
  Building,
  Fingerprint,
  Calculator,
  Navigation,
  Info,
  Menu,
  X,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react'
import MarketAnalysis from './pages/MarketAnalysis'
import RevenueBenchmarking from './pages/RevenueBenchmarking'
import PLMethodology from './pages/PLMethodology'
import MetroObservatory from './pages/MetroObservatory'
import RouteSuggestionDashboard from './pages/RouteSuggestionDashboard'
import HubStrength from './pages/HubStrength'
import HubDNA from './pages/HubDNA'
import HubDetailPage from './pages/HubDetailPage'
import NetworkMap from './pages/NetworkMap'
import AirportAnalysis from './pages/AirportAnalysis'
import About from './pages/About'
import RouteExplorer from './pages/RouteExplorer'
import { CompareProvider } from './contexts/CompareContext'
import CompareTray from './components/CompareTray'

function Footer() {
  return (
    <footer className="border-t border-gray-200 bg-white px-6 py-4 mt-auto">
      <div className="max-w-5xl mx-auto flex items-center justify-between text-xs text-gray-400">
        <span>&copy; {new Date().getFullYear()} Lucas Diaz. All rights reserved.</span>
        <div className="flex items-center gap-4">
          <a href="https://www.linkedin.com/in/lucas-diaz430/" target="_blank" rel="noopener noreferrer" className="hover:text-gray-600 transition-colors flex items-center gap-1">
            <svg className="w-3.5 h-3.5" viewBox="0 0 24 24" fill="currentColor"><path d="M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433a2.062 2.062 0 01-2.063-2.065 2.064 2.064 0 112.063 2.065zm1.782 13.019H3.555V9h3.564v11.452zM22.225 0H1.771C.792 0 0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24 23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0h.003z"/></svg>
            LinkedIn
          </a>
          <a href="mailto:lucasrdiaz1240@gmail.com" className="hover:text-gray-600 transition-colors flex items-center gap-1">
            <svg className="w-3.5 h-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><rect x="2" y="4" width="20" height="16" rx="2"/><path d="m22 7-8.97 5.7a1.94 1.94 0 0 1-2.06 0L2 7"/></svg>
            Email
          </a>
        </div>
      </div>
    </footer>
  )
}

const queryClient = new QueryClient()

const NAV_ITEMS = [
  { path: '/', label: 'Network Map', icon: Map },
  { path: '/markets', label: 'Market Analysis', icon: BarChart3 },
  { path: '/demand', label: 'New Route Ideas', icon: Lightbulb },
  { path: '/airports', label: 'Airport Analysis', icon: Plane },
  { path: '/route', label: 'Route Explorer', icon: Navigation },
  { path: '/revenue', label: 'Airport P&L', icon: DollarSign },
  { path: '/pl-methodology', label: 'P&L Methodology', icon: Calculator },
  { path: '/metro', label: 'Metro Observatory', icon: Building2 },
  { path: '/hubs', label: 'Hub Strength', icon: Building },
  { path: '/hub-dna', label: 'Hub DNA', icon: Fingerprint },
  { path: '/about', label: 'About', icon: Info },
]

function Sidebar({ open, setOpen, collapsed, setCollapsed }) {
  return (
    <>
      {/* Mobile hamburger button */}
      <button
        onClick={() => setOpen(true)}
        className="fixed top-3 left-3 z-50 md:hidden bg-gray-900 text-white p-2 rounded-lg shadow-lg"
      >
        <Menu size={20} />
      </button>

      {/* Overlay for mobile */}
      {open && (
        <div
          className="fixed inset-0 bg-black/50 z-40 md:hidden"
          onClick={() => setOpen(false)}
        />
      )}

      {/* Sidebar — full height, collapsible on desktop */}
      <aside
        className={`
          fixed md:static z-50 top-0 left-0 h-screen
          bg-gray-900 text-white flex flex-col shrink-0
          transform transition-all duration-200 ease-in-out
          ${open ? 'translate-x-0' : '-translate-x-full'}
          md:translate-x-0
          ${collapsed ? 'md:w-14' : 'md:w-64'}
        `}
        style={{ width: collapsed ? undefined : undefined }}
      >
        <div className={`flex items-center justify-between ${collapsed ? 'px-2 py-4' : 'px-4 py-4'} mb-2`}>
          {!collapsed && (
            <div>
              <h1 className="text-lg font-bold tracking-wide">AirlineViz</h1>
              <p className="text-xs text-gray-400 mt-1">Network Strategy Dashboard</p>
            </div>
          )}
          {/* Desktop collapse toggle */}
          <button
            onClick={() => setCollapsed((c) => !c)}
            className="hidden md:flex text-gray-400 hover:text-white p-1 rounded transition-colors"
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {collapsed ? <ChevronRight size={18} /> : <ChevronLeft size={18} />}
          </button>
          {/* Mobile close */}
          <button onClick={() => setOpen(false)} className="md:hidden text-gray-400 hover:text-white">
            <X size={20} />
          </button>
        </div>
        <nav className="flex-1 space-y-1 overflow-y-auto px-2">
          {NAV_ITEMS.map(({ path, label, icon: Icon }) => (
            <NavLink
              key={path}
              to={path}
              end={path === '/'}
              onClick={() => setOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-lg text-sm transition-colors ${
                  collapsed ? 'justify-center px-2 py-2' : 'px-3 py-2'
                } ${
                  isActive
                    ? 'bg-blue-600 text-white'
                    : 'text-gray-300 hover:bg-gray-800 hover:text-white'
                }`
              }
              title={collapsed ? label : undefined}
            >
              <Icon size={18} />
              {!collapsed && label}
            </NavLink>
          ))}
        </nav>
      </aside>
    </>
  )
}

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  return (
    <QueryClientProvider client={queryClient}>
      <CompareProvider>
        <BrowserRouter>
          <div className="flex h-screen bg-gray-50 overflow-hidden">
            <Sidebar open={sidebarOpen} setOpen={setSidebarOpen} collapsed={sidebarCollapsed} setCollapsed={setSidebarCollapsed} />
            <main className="flex-1 overflow-auto h-screen flex flex-col">
              <div className="flex-1">
                <Routes>
                  <Route path="/" element={<NetworkMap />} />
                  <Route path="/markets" element={<MarketAnalysis />} />
                  <Route path="/demand" element={<RouteSuggestionDashboard />} />
                  <Route path="/airports" element={<AirportAnalysis />} />
                  <Route path="/route" element={<RouteExplorer />} />
                  <Route path="/revenue" element={<RevenueBenchmarking />} />
                  <Route path="/pl-methodology" element={<PLMethodology />} />
                  <Route path="/metro" element={<MetroObservatory />} />
                  <Route path="/hubs" element={<HubStrength />} />
                  <Route path="/hubs/:airport/:carrier" element={<HubDetailPage />} />
                  <Route path="/hub-dna" element={<HubDNA />} />
                  <Route path="/about" element={<About />} />
                </Routes>
              </div>
              <Footer />
            </main>
          </div>
          <CompareTray />
        </BrowserRouter>
      </CompareProvider>
    </QueryClientProvider>
  )
}
