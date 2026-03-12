// ── Edit your info here ──────────────────────────────────────────
const PROFILE = {
  name: 'Lucas Diaz',
  title: 'Senior Computer Science Student',
  bio: 'Senior CS student with a passion for aviation and the airline industry. Building data-driven tools to explore network planning, route analysis, and hub strategy.',
  photo: null, // optional: '/path/to/photo.jpg'
  links: [
    { label: 'LinkedIn', url: 'https://www.linkedin.com/in/lucas-diaz430/', icon: 'linkedin' },
    { label: 'Email', url: 'mailto:lucasrdiaz1240@gmail.com', icon: 'mail' },
    // Add more links as needed:
    // { label: 'GitHub', url: 'https://github.com/YOUR-USER', icon: 'github' },
    // { label: 'Twitter / X', url: 'https://x.com/YOUR-HANDLE', icon: 'twitter' },
    // { label: 'Website', url: 'https://yoursite.com', icon: 'globe' },
  ],
}

const DATA_SOURCES = [
  { name: 'BTS T-100 Domestic & International Segments', description: 'Carrier-level traffic, seats, and departures on every US route (census data).' },
  { name: 'BTS DB1B Origin & Destination Survey', description: '10% ticket sample with fares, itineraries, and market-level passenger flows.' },
  { name: 'BTS DB1C Coupon-Level Data', description: '~40% sample coupon-level itinerary data (Q3 2025+) for comprehensive market coverage.' },
  { name: 'DOT Form 41 Financial Data', description: 'Airline cost and revenue reporting by carrier and entity.' },
  { name: 'Census Bureau ACS (DP03/DP05)', description: 'Metro-level demographics, income, and population estimates.' },
  { name: 'BEA CAINC1 Personal Income', description: 'County and metro personal income series.' },
  { name: 'BLS LAUS', description: 'Local area unemployment and labor force statistics.' },
  { name: 'Census CBSA Shapefiles', description: 'Metropolitan statistical area boundaries for geographic mapping.' },
]
// ─────────────────────────────────────────────────────────────────

function LinkIcon({ type }) {
  if (type === 'linkedin') return (
    <svg className="w-5 h-5" fill="currentColor" viewBox="0 0 24 24"><path d="M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433a2.062 2.062 0 01-2.063-2.065 2.064 2.064 0 112.063 2.065zm1.782 13.019H3.555V9h3.564v11.452zM22.225 0H1.771C.792 0 0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24 23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0h.003z"/></svg>
  )
  if (type === 'mail') return (
    <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}><path strokeLinecap="round" strokeLinejoin="round" d="M21.75 6.75v10.5a2.25 2.25 0 01-2.25 2.25h-15a2.25 2.25 0 01-2.25-2.25V6.75m19.5 0A2.25 2.25 0 0019.5 4.5h-15a2.25 2.25 0 00-2.25 2.25m19.5 0v.243a2.25 2.25 0 01-1.07 1.916l-7.5 4.615a2.25 2.25 0 01-2.36 0L3.32 8.91a2.25 2.25 0 01-1.07-1.916V6.75" /></svg>
  )
  if (type === 'github') return (
    <svg className="w-5 h-5" fill="currentColor" viewBox="0 0 24 24"><path d="M12 0C5.374 0 0 5.373 0 12c0 5.302 3.438 9.8 8.207 11.387.599.111.793-.261.793-.577v-2.234c-3.338.726-4.033-1.416-4.033-1.416-.546-1.387-1.333-1.756-1.333-1.756-1.089-.745.083-.729.083-.729 1.205.084 1.839 1.237 1.839 1.237 1.07 1.834 2.807 1.304 3.492.997.107-.775.418-1.305.762-1.604-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23A11.509 11.509 0 0112 5.803c1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222v3.293c0 .319.192.694.801.576C20.566 21.797 24 17.3 24 12c0-6.627-5.373-12-12-12z"/></svg>
  )
  if (type === 'twitter') return (
    <svg className="w-5 h-5" fill="currentColor" viewBox="0 0 24 24"><path d="M18.244 2.25h3.308l-7.227 8.26 8.502 11.24H16.17l-5.214-6.817L4.99 21.75H1.68l7.73-8.835L1.254 2.25H8.08l4.713 6.231zm-1.161 17.52h1.833L7.084 4.126H5.117z"/></svg>
  )
  if (type === 'globe') return (
    <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}><path strokeLinecap="round" strokeLinejoin="round" d="M12 21a9.004 9.004 0 008.716-6.747M12 21a9.004 9.004 0 01-8.716-6.747M12 21c2.485 0 4.5-4.03 4.5-9S14.485 3 12 3m0 18c-2.485 0-4.5-4.03-4.5-9S9.515 3 12 3m0 0a8.997 8.997 0 017.843 4.582M12 3a8.997 8.997 0 00-7.843 4.582m15.686 0A11.953 11.953 0 0112 10.5c-2.998 0-5.74-1.1-7.843-2.918m15.686 0A8.959 8.959 0 0121 12c0 .778-.099 1.533-.284 2.253m0 0A17.919 17.919 0 0112 16.5a17.92 17.92 0 01-8.716-2.247m0 0A9 9 0 013 12c0-1.47.353-2.856.978-4.082" /></svg>
  )
  return null
}

export default function About() {
  return (
    <div className="h-full overflow-auto bg-gray-50">
      <div className="max-w-3xl mx-auto px-6 py-10 space-y-8">

        {/* Profile card */}
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-8">
          <div className="flex items-start gap-6">
            {PROFILE.photo && (
              <img src={PROFILE.photo} alt={PROFILE.name} className="w-20 h-20 rounded-full object-cover shrink-0" />
            )}
            <div className="flex-1">
              <h1 className="text-2xl font-bold text-gray-900">{PROFILE.name}</h1>
              {PROFILE.title && <p className="text-sm text-gray-500 mt-1">{PROFILE.title}</p>}
              {PROFILE.bio && <p className="text-sm text-gray-600 mt-3 leading-relaxed">{PROFILE.bio}</p>}
            </div>
          </div>

          {/* Contact links */}
          <div className="flex flex-wrap gap-3 mt-6">
            {PROFILE.links.map((link) => (
              <a
                key={link.label}
                href={link.url}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg border border-gray-200 text-sm font-medium text-gray-700 hover:bg-gray-50 hover:border-gray-300 transition-colors"
              >
                <LinkIcon type={link.icon} />
                {link.label}
              </a>
            ))}
          </div>
        </div>

        {/* About the project */}
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-8">
          <h2 className="text-lg font-bold text-gray-900 mb-3">About This Project</h2>
          <p className="text-sm text-gray-600 leading-relaxed">
            AirlineViz is a network strategy dashboard built for analyzing US airline operations,
            route performance, hub dynamics, and metro-level economic indicators. It combines
            multiple federal datasets into an interactive platform for exploring market structure,
            carrier positioning, and growth opportunities.
          </p>
        </div>

        {/* Data sources */}
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-8">
          <h2 className="text-lg font-bold text-gray-900 mb-4">Data Sources</h2>
          <div className="space-y-3">
            {DATA_SOURCES.map((ds) => (
              <div key={ds.name} className="flex gap-3">
                <div className="w-1.5 h-1.5 rounded-full bg-indigo-400 mt-2 shrink-0" />
                <div>
                  <div className="text-sm font-semibold text-gray-800">{ds.name}</div>
                  <div className="text-xs text-gray-500 mt-0.5">{ds.description}</div>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Tech stack */}
        <div className="bg-white rounded-xl border border-gray-200 shadow-sm p-8">
          <h2 className="text-lg font-bold text-gray-900 mb-3">Built With</h2>
          <div className="flex flex-wrap gap-2">
            {['React', 'Vite', 'Tailwind CSS', 'Recharts', 'deck.gl', 'MapLibre', 'FastAPI', 'Pandas', 'Parquet'].map((t) => (
              <span key={t} className="px-3 py-1 rounded-full bg-gray-100 text-xs font-medium text-gray-600">
                {t}
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}
