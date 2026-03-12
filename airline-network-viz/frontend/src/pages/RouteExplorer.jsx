import { useState, useEffect, useMemo, useRef, useCallback } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import {
  ComposedChart, Area, Line, XAxis, YAxis, Tooltip,
  ResponsiveContainer, CartesianGrid, BarChart, Bar, Cell,
} from 'recharts'
import { useRouteProfile } from '../hooks/useMarkets'
import { useAirportSearch } from '../hooks/useGrowthAnalytics'

function fmt(n) {
  if (n == null) return '—'
  if (Math.abs(n) >= 1e6) return `${(n / 1e6).toFixed(1)}M`
  if (Math.abs(n) >= 1e3) return `${(n / 1e3).toFixed(1)}K`
  return n.toLocaleString()
}

function fmtTime(min) {
  if (min == null) return '—'
  const h = Math.floor(min / 60)
  const m = min % 60
  return h > 0 ? `${h}h ${m}m` : `${m}m`
}

function carrierLogoUrl(c) { return `/logos/${c}.svg` }

const CARRIER_COLORS = [
  '#6366f1', '#3b82f6', '#10b981', '#f59e0b', '#ef4444',
  '#8b5cf6', '#ec4899', '#14b8a6', '#f97316', '#64748b',
]

export default function RouteExplorer() {
  const location = useLocation()
  const navigate = useNavigate()
  const [originInput, setOriginInput] = useState('')
  const [destInput, setDestInput] = useState('')
  const [originQuery, setOriginQuery] = useState('')
  const [destQuery, setDestQuery] = useState('')
  const [showOriginDrop, setShowOriginDrop] = useState(false)
  const [showDestDrop, setShowDestDrop] = useState(false)
  const [origin, setOrigin] = useState(null)
  const [dest, setDest] = useState(null)
  const [expandedCarrier, setExpandedCarrier] = useState(null)
  const originRef = useRef(null)
  const destRef = useRef(null)

  // Receive from navigation
  useEffect(() => {
    if (location.state?.origin && location.state?.dest) {
      setOrigin(location.state.origin)
      setDest(location.state.dest)
      setOriginInput(location.state.origin)
      setDestInput(location.state.dest)
    }
  }, [location.state])

  // Debounced search
  useEffect(() => {
    if (originInput.length < 2) { setOriginQuery(''); return }
    const t = setTimeout(() => setOriginQuery(originInput), 300)
    return () => clearTimeout(t)
  }, [originInput])

  useEffect(() => {
    if (destInput.length < 2) { setDestQuery(''); return }
    const t = setTimeout(() => setDestQuery(destInput), 300)
    return () => clearTimeout(t)
  }, [destInput])

  // Click outside
  useEffect(() => {
    function handler(e) {
      if (originRef.current && !originRef.current.contains(e.target)) setShowOriginDrop(false)
      if (destRef.current && !destRef.current.contains(e.target)) setShowDestDrop(false)
    }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [])

  const { data: originResults } = useAirportSearch(originQuery)
  const { data: destResults } = useAirportSearch(destQuery)
  const { data, isLoading, error } = useRouteProfile({ origin, dest })

  const chartData = useMemo(() => {
    if (!data?.history) return []
    return data.history.map(q => ({
      label: `${q.year} Q${q.quarter}`,
      passengers: q.passengers_t100,
      seats: q.seats_t100,
      fare: q.fare,
      loadFactor: q.load_factor != null ? +(q.load_factor * 100).toFixed(1) : null,
    }))
  }, [data])

  const historyPeriod = useMemo(() => {
    if (!chartData.length) return null
    return `${chartData[0].label} – ${chartData[chartData.length - 1].label}`
  }, [chartData])

  const yFmt = (v) => {
    if (Math.abs(v) >= 1e6) return `${(v / 1e6).toFixed(1)}M`
    if (Math.abs(v) >= 1e3) return `${(v / 1e3).toFixed(0)}K`
    return v
  }

  function AirportDropdown({ results, show, onSelect }) {
    if (!show || !results?.airports?.length) return null
    return (
      <div className="absolute top-full left-0 mt-1 bg-white rounded-lg border border-gray-200 shadow-xl z-50 w-72 max-h-60 overflow-y-auto">
        {results.airports.map((apt) => (
          <div
            key={apt.code}
            className="flex items-center gap-2 px-3 py-2 border-b border-gray-50 last:border-0 cursor-pointer hover:bg-indigo-50 transition-colors"
            onClick={() => onSelect(apt.code)}
          >
            <span className="font-bold text-gray-800 font-mono text-xs">{apt.code}</span>
            <div className="flex-1 min-w-0">
              <div className="text-[11px] text-gray-600 truncate">{apt.city}{apt.state ? `, ${apt.state}` : ''}</div>
              {apt.airport_name && <div className="text-[9px] text-gray-400 truncate">{apt.airport_name}</div>}
            </div>
          </div>
        ))}
      </div>
    )
  }

  return (
    <div className="h-full overflow-auto bg-gray-50">
      <div className="max-w-5xl mx-auto px-6 py-6 space-y-6">

        {/* Search inputs */}
        <div className="flex items-center gap-3 flex-wrap">
          <div className="relative" ref={originRef}>
            <label className="block text-[10px] text-gray-400 uppercase tracking-wide mb-1">From</label>
            <input
              value={originInput}
              onChange={(e) => { setOriginInput(e.target.value); setShowOriginDrop(true) }}
              onFocus={() => { if (originInput.length >= 2) setShowOriginDrop(true) }}
              placeholder="City or code..."
              className="w-48 text-sm border border-gray-200 rounded-lg px-3 py-2 focus:outline-none focus:ring-2 focus:ring-indigo-400 bg-white"
            />
            <AirportDropdown results={originResults} show={showOriginDrop && originQuery.length >= 2} onSelect={(code) => {
              setOrigin(code); setOriginInput(code); setShowOriginDrop(false)
            }} />
          </div>

          <div className="self-end pb-2">
            <svg className="w-5 h-5 text-gray-300" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M17 8l4 4m0 0l-4 4m4-4H3" />
            </svg>
          </div>

          <div className="relative" ref={destRef}>
            <label className="block text-[10px] text-gray-400 uppercase tracking-wide mb-1">To</label>
            <input
              value={destInput}
              onChange={(e) => { setDestInput(e.target.value); setShowDestDrop(true) }}
              onFocus={() => { if (destInput.length >= 2) setShowDestDrop(true) }}
              placeholder="City or code..."
              className="w-48 text-sm border border-gray-200 rounded-lg px-3 py-2 focus:outline-none focus:ring-2 focus:ring-indigo-400 bg-white"
            />
            <AirportDropdown results={destResults} show={showDestDrop && destQuery.length >= 2} onSelect={(code) => {
              setDest(code); setDestInput(code); setShowDestDrop(false)
            }} />
          </div>

          {origin && dest && (
            <button
              className="self-end mb-0.5 px-3 py-2 text-xs font-medium text-gray-500 hover:text-gray-700 hover:bg-gray-100 rounded-lg transition-colors"
              onClick={() => {
                const tmp = origin; setOrigin(dest); setDest(tmp)
                setOriginInput(dest); setDestInput(origin)
              }}
            >
              Swap
            </button>
          )}
        </div>

        {/* Loading / Error / Empty */}
        {isLoading && <div className="text-center text-gray-400 py-12">Loading route data...</div>}
        {error && <div className="text-center text-red-500 py-12">{error.message || 'Route not found'}</div>}
        {!origin && !dest && !isLoading && (
          <div className="text-center text-gray-400 py-20 text-sm">
            Enter an origin and destination to explore a route.
          </div>
        )}

        {data && (
          <>
            {/* Route header */}
            <div className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden">
              <div className="px-6 py-5">
                {/* Airport pair */}
                <div className="flex items-center gap-4">
                  <div className="text-center">
                    <div className="text-3xl font-black text-gray-900 font-mono">{data.origin.code}</div>
                    <div className="text-xs text-gray-500 mt-0.5">{data.origin.city}{data.origin.state ? `, ${data.origin.state}` : ''}</div>
                  </div>
                  <div className="flex-1 flex items-center gap-2 px-4">
                    <div className="flex-1 h-px bg-gray-200" />
                    <div className="text-center shrink-0">
                      <svg className="w-5 h-5 text-indigo-400 mx-auto" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
                        <path strokeLinecap="round" strokeLinejoin="round" d="M6 12L3.269 3.126A59.768 59.768 0 0121.485 12 59.77 59.77 0 013.27 20.876L5.999 12zm0 0h7.5" />
                      </svg>
                      {data.distance_miles && (
                        <div className="text-[10px] text-gray-400 mt-0.5">{Math.round(data.distance_miles).toLocaleString()} mi</div>
                      )}
                    </div>
                    <div className="flex-1 h-px bg-gray-200" />
                  </div>
                  <div className="text-center">
                    <div className="text-3xl font-black text-gray-900 font-mono">{data.destination.code}</div>
                    <div className="text-xs text-gray-500 mt-0.5">{data.destination.city}{data.destination.state ? `, ${data.destination.state}` : ''}</div>
                  </div>
                </div>

                {/* Key stats row */}
                <div className="flex items-center justify-center gap-6 mt-5 flex-wrap">
                  <div className="text-center">
                    <div className="text-[10px] text-gray-400 uppercase tracking-wide">Flight Time</div>
                    <div className="text-lg font-bold text-gray-900 mt-0.5">{fmtTime(data.block_time_min)}</div>
                    {data.air_time_min && data.block_time_min && data.block_time_min !== data.air_time_min && (
                      <div className="text-[10px] text-gray-400">{fmtTime(data.air_time_min)} in air</div>
                    )}
                    {data.carrier_period && <div className="text-[9px] text-gray-300 mt-0.5">{data.carrier_period}</div>}
                  </div>
                  <div className="w-px h-8 bg-gray-200" />
                  <div className="text-center">
                    <div className="text-[10px] text-gray-400 uppercase tracking-wide">Avg Fare</div>
                    <div className="text-lg font-bold text-gray-900 mt-0.5">
                      {data.avg_fare ? `$${data.avg_fare}` : '—'}
                    </div>
                    {data.fare_range && (
                      <div className="text-[10px] text-gray-400">${data.fare_range.low} – ${data.fare_range.high}</div>
                    )}
                    {data.fare_period && <div className="text-[9px] text-gray-300 mt-0.5">{data.fare_period}</div>}
                  </div>
                  <div className="w-px h-8 bg-gray-200" />
                  <div className="text-center">
                    <div className="text-[10px] text-gray-400 uppercase tracking-wide">Airlines</div>
                    <div className="text-lg font-bold text-gray-900 mt-0.5">{data.carriers?.length || 0}</div>
                    <div className="text-[10px] text-gray-400">nonstop</div>
                    {data.carrier_period && <div className="text-[9px] text-gray-300 mt-0.5">{data.carrier_period}</div>}
                  </div>
                  <div className="w-px h-8 bg-gray-200" />
                  <div className="text-center">
                    <div className="text-[10px] text-gray-400 uppercase tracking-wide">Distance</div>
                    <div className="text-lg font-bold text-gray-900 mt-0.5">
                      {data.distance_miles ? `${Math.round(data.distance_miles).toLocaleString()} mi` : '—'}
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Carrier breakdown */}
            {data.carriers?.length > 0 && (
              <div className="bg-white rounded-xl border border-gray-200 shadow-sm overflow-hidden">
                <div className="px-5 py-3 border-b border-gray-100 flex items-baseline justify-between">
                  <h3 className="text-sm font-semibold text-gray-700">Airlines on This Route</h3>
                  {data.carrier_period && <span className="text-[10px] text-gray-400">{data.carrier_period}</span>}
                </div>
                {data.carriers.map((c, i) => (
                  <div key={c.carrier} className="border-b border-gray-100 last:border-0">
                    <button
                      className="w-full flex items-center gap-3 px-5 py-3 hover:bg-gray-50 transition-colors text-left"
                      onClick={() => setExpandedCarrier(expandedCarrier === c.carrier ? null : c.carrier)}
                    >
                      <img
                        src={carrierLogoUrl(c.carrier)}
                        alt={c.carrier}
                        className="w-6 h-6 rounded-full shrink-0"
                        onError={e => { e.target.style.display = 'none' }}
                      />
                      <span className="font-bold text-gray-800 text-sm font-mono w-8">{c.carrier}</span>
                      <div className="flex-1 min-w-0">
                        <div className="text-xs text-gray-500 truncate">{c.carrier_name}</div>
                      </div>
                      <div className="flex items-center gap-4 text-right shrink-0">
                        {c.block_time_min && (
                          <div>
                            <div className="text-xs font-semibold text-gray-700">{fmtTime(c.block_time_min)}</div>
                            <div className="text-[9px] text-gray-400">block time</div>
                          </div>
                        )}
                        <div>
                          <div className="text-xs font-semibold text-gray-700">{fmt(c.passengers)}</div>
                          <div className="text-[9px] text-gray-400">pax/yr</div>
                        </div>
                        {c.load_factor != null && (
                          <div>
                            <div className="text-xs font-semibold text-gray-700">{(c.load_factor * 100).toFixed(0)}%</div>
                            <div className="text-[9px] text-gray-400">LF</div>
                          </div>
                        )}
                      </div>
                      <svg className={`w-4 h-4 text-gray-400 transition-transform ${expandedCarrier === c.carrier ? 'rotate-180' : ''}`} fill="none" viewBox="0 0 24 24" stroke="currentColor">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
                      </svg>
                    </button>

                    {expandedCarrier === c.carrier && (
                      <div className="bg-gray-50 px-5 py-3">
                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
                          <div>
                            <div className="text-[10px] text-gray-400 uppercase">Seats</div>
                            <div className="text-sm font-bold text-gray-800">{fmt(c.seats)}</div>
                          </div>
                          <div>
                            <div className="text-[10px] text-gray-400 uppercase">Departures</div>
                            <div className="text-sm font-bold text-gray-800">{fmt(c.departures)}</div>
                          </div>
                          <div>
                            <div className="text-[10px] text-gray-400 uppercase">Seat Share</div>
                            <div className="text-sm font-bold text-gray-800">{c.seat_share != null ? (c.seat_share * 100).toFixed(1) + '%' : '—'}</div>
                          </div>
                          <div>
                            <div className="text-[10px] text-gray-400 uppercase">Aircraft</div>
                            <div className="text-sm font-bold text-gray-800 truncate">{c.aircraft || '—'}</div>
                          </div>
                        </div>
                        <div className="mt-3 flex gap-2">
                          <button
                            className="text-[11px] text-indigo-600 font-medium hover:underline"
                            onClick={() => navigate('/markets', { state: { origin, dest } })}
                          >
                            Market Analysis →
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}

            {/* Charts */}
            {chartData.length > 0 && (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {/* Passengers & Seats */}
                <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-sm">
                  <div className="flex items-baseline justify-between mb-3">
                    <h3 className="text-sm font-semibold text-gray-700">Traffic Trend</h3>
                    {historyPeriod && <span className="text-[10px] text-gray-400">{historyPeriod}</span>}
                  </div>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <ComposedChart data={chartData} margin={{ top: 5, right: 5, left: -10, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                        <XAxis dataKey="label" tick={{ fontSize: 10 }} interval="preserveStartEnd" />
                        <YAxis tick={{ fontSize: 10 }} tickFormatter={yFmt} />
                        <Tooltip contentStyle={{ fontSize: 12 }} formatter={(v, name) => [fmt(v), name === 'seats' ? 'Seats' : 'Passengers']} />
                        <Area type="monotone" dataKey="seats" fill="#dbeafe" stroke="#3b82f6" strokeWidth={1} name="seats" />
                        <Area type="monotone" dataKey="passengers" fill="#e0e7ff" stroke="#6366f1" strokeWidth={1.5} name="passengers" />
                      </ComposedChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Load Factor */}
                <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-sm">
                  <div className="flex items-baseline justify-between mb-3">
                    <h3 className="text-sm font-semibold text-gray-700">Load Factor</h3>
                    {historyPeriod && <span className="text-[10px] text-gray-400">{historyPeriod}</span>}
                  </div>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <ComposedChart data={chartData} margin={{ top: 5, right: 5, left: -10, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                        <XAxis dataKey="label" tick={{ fontSize: 10 }} interval="preserveStartEnd" />
                        <YAxis tick={{ fontSize: 10 }} domain={[50, 100]} tickFormatter={v => `${v}%`} />
                        <Tooltip contentStyle={{ fontSize: 12 }} formatter={(v) => [`${v}%`, 'Load Factor']} />
                        <Line type="monotone" dataKey="loadFactor" stroke="#10b981" strokeWidth={2} dot={false} />
                      </ComposedChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Fare Trend */}
                <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-sm">
                  <div className="flex items-baseline justify-between mb-3">
                    <h3 className="text-sm font-semibold text-gray-700">Average Fare</h3>
                    {historyPeriod && <span className="text-[10px] text-gray-400">{historyPeriod}</span>}
                  </div>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <ComposedChart data={chartData} margin={{ top: 5, right: 5, left: -10, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                        <XAxis dataKey="label" tick={{ fontSize: 10 }} interval="preserveStartEnd" />
                        <YAxis tick={{ fontSize: 10 }} tickFormatter={v => `$${v}`} />
                        <Tooltip contentStyle={{ fontSize: 12 }} formatter={(v) => [`$${Math.round(v)}`, 'Avg Fare']} />
                        <Line type="monotone" dataKey="fare" stroke="#f59e0b" strokeWidth={2} dot={false} />
                      </ComposedChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Carrier seat share bar */}
                {data.carriers?.length > 1 && (
                  <div className="bg-white rounded-xl border border-gray-200 p-5 shadow-sm">
                    <div className="flex items-baseline justify-between mb-3">
                      <h3 className="text-sm font-semibold text-gray-700">Seat Share by Airline</h3>
                      {data.carrier_period && <span className="text-[10px] text-gray-400">{data.carrier_period}</span>}
                    </div>
                    <div className="h-52">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={data.carriers.map(c => ({
                            carrier: c.carrier,
                            share: c.seat_share != null ? +(c.seat_share * 100).toFixed(1) : 0,
                          }))}
                          layout="vertical"
                          margin={{ left: 35, right: 20 }}
                        >
                          <XAxis type="number" domain={[0, 100]} tickFormatter={v => `${v}%`} tick={{ fontSize: 10 }} />
                          <YAxis type="category" dataKey="carrier" tick={{ fontSize: 11, fontFamily: 'monospace' }} width={35} />
                          <Tooltip formatter={(v) => [`${v}%`, 'Seat Share']} contentStyle={{ fontSize: 12 }} />
                          <Bar dataKey="share" radius={[0, 4, 4, 0]}>
                            {data.carriers.map((_, i) => (
                              <Cell key={i} fill={CARRIER_COLORS[i % CARRIER_COLORS.length]} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                )}
              </div>
            )}
          </>
        )}
      </div>
    </div>
  )
}
