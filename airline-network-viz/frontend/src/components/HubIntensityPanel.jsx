import React, { useState, useMemo, useRef, useEffect, useCallback } from 'react'
import { ChevronDown, ChevronRight, AlertTriangle, Plane } from 'lucide-react'
import { useHubIntensity, useHubLeaderboard, useHubDetail, useConnRoutes, useFeederDetail } from '../hooks/useHubStrength'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend,
} from 'recharts'
import ArchetypeBadge from './ArchetypeBadge'
import maplibregl from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'
import { MapboxOverlay } from '@deck.gl/mapbox'
import { ArcLayer, ScatterplotLayer } from 'deck.gl'

const CONN_MAP_STYLE = {
  version: 8,
  sources: {
    'topo-tiles': {
      type: 'raster',
      tiles: ['https://tile.opentopomap.org/{z}/{x}/{y}.png'],
      tileSize: 256,
      attribution: '&copy; OpenTopoMap contributors',
    },
  },
  layers: [{ id: 'topo', type: 'raster', source: 'topo-tiles' }],
}

const CARRIER_COLORS_HEX = {
  AA: '#E31837', DL: '#003366', UA: '#005DAA', WN: '#F9B612',
  AS: '#00487C', B6: '#003876', NK: '#FFC700', F9: '#00854A',
  HA: '#6B1F7C', G4: '#F7941D',
}

function hexToRgb(hex) {
  if (!hex) return [107, 114, 128]
  const r = parseInt(hex.slice(1, 3), 16)
  const g = parseInt(hex.slice(3, 5), 16)
  const b = parseInt(hex.slice(5, 7), 16)
  return [r, g, b]
}

/* ── Hover Card ── */

function HoverCard({ children, card, width = 260 }) {
  const [show, setShow] = useState(false)
  const [pos, setPos] = useState({ x: 0, y: 0 })
  const ref = useRef(null)
  const timeout = useRef(null)

  const onEnter = (e) => {
    clearTimeout(timeout.current)
    const rect = ref.current?.getBoundingClientRect()
    if (rect) {
      setPos({ x: rect.left + rect.width / 2, y: rect.bottom + 6 })
    }
    timeout.current = setTimeout(() => setShow(true), 250)
  }
  const onLeave = () => {
    clearTimeout(timeout.current)
    setShow(false)
  }

  return (
    <span
      ref={ref}
      className="relative inline-flex"
      onMouseEnter={onEnter}
      onMouseLeave={onLeave}
    >
      {children}
      {show && (
        <div
          className="fixed z-[100] bg-white border border-gray-200 rounded-lg shadow-xl p-3 text-xs text-gray-700 leading-relaxed pointer-events-none"
          style={{
            left: Math.min(pos.x - width / 2, window.innerWidth - width - 16),
            top: pos.y,
            width,
          }}
        >
          {card}
        </div>
      )}
    </span>
  )
}

/* ── Formatters ── */

function fmtNum(v) {
  if (v == null) return '\u2014'
  return Math.round(v).toLocaleString()
}

function fmtPct(v) {
  if (v == null) return '\u2014'
  return (v * 100).toFixed(1) + '%'
}

function fmtCircuity(v) {
  if (v == null || isNaN(v)) return '\u2014'
  return v.toFixed(2) + '\u00D7'
}

function flowEfficiency(v) {
  if (v == null || isNaN(v)) return { label: '\u2014', color: 'text-gray-400' }
  if (v <= 1.15) return { label: `${v.toFixed(2)}\u00D7 Efficient`, color: 'text-green-600' }
  if (v <= 1.30) return { label: `${v.toFixed(2)}\u00D7 Normal`, color: 'text-gray-600' }
  return { label: `${v.toFixed(2)}\u00D7 High Detour`, color: 'text-amber-600' }
}

function fmtYoY(v) {
  if (v == null) return '\u2014'
  const pct = (v * 100).toFixed(0)
  return (v >= 0 ? '+' : '') + pct + '%'
}

function fmtPax(v) {
  if (v == null) return '\u2014'
  if (v >= 1e6) return (v / 1e6).toFixed(1) + 'M'
  if (v >= 1e3) return (v / 1e3).toFixed(0) + 'K'
  return v.toLocaleString()
}

/* ── Fleet Mix Bar ── */

function FleetMixBar({ d, onClick }) {
  const rj = d.pct_regional, nb = d.pct_narrowbody, wb = d.pct_widebody, gauge = d.avg_gauge
  if (rj == null && nb == null && wb == null) return <span className="text-gray-300 text-xs">{'\u2014'}</span>
  const r = (rj || 0) * 100, n = (nb || 0) * 100, w = (wb || 0) * 100
  return (
    <div
      className={`flex items-center gap-1.5 ${onClick ? 'cursor-pointer hover:opacity-80' : ''}`}
      onClick={onClick}
    >
      <div className="flex h-3 rounded overflow-hidden" style={{ width: 80 }}>
        {n > 0 && <div className="bg-blue-500" style={{ width: `${n}%` }} />}
        {r > 0 && <div className="bg-orange-400" style={{ width: `${r}%` }} />}
        {w > 0 && <div className="bg-purple-500" style={{ width: `${w}%` }} />}
      </div>
      {onClick && <span className="text-[10px] text-indigo-400">detail</span>}
    </div>
  )
}

function FleetMixDetail({ d }) {
  const rj = (d.pct_regional || 0) * 100
  const nb = (d.pct_narrowbody || 0) * 100
  const wb = (d.pct_widebody || 0) * 100
  const gauge = d.avg_gauge
  const items = [
    { label: 'Narrowbody', pct: nb, color: 'bg-blue-500', desc: 'A320/B737 family — 130-200 seats' },
    { label: 'Regional Jet', pct: rj, color: 'bg-orange-400', desc: 'CRJ/ERJ/E-Jet — 50-100 seats' },
    { label: 'Widebody', pct: wb, color: 'bg-purple-500', desc: 'B777/B787/A330/A350 — 250-400 seats' },
  ].filter(i => i.pct > 0)

  return (
    <div className="bg-gray-50 border border-gray-200 rounded-lg p-3 space-y-2">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold text-gray-700">Fleet Composition</span>
        {gauge != null && (
          <span className="text-xs text-gray-500">Avg gauge: <strong>{Math.round(gauge)}</strong> seats</span>
        )}
      </div>
      {items.map(item => (
        <div key={item.label} className="flex items-center gap-2">
          <div className={`w-3 h-3 rounded ${item.color} shrink-0`} />
          <span className="text-xs font-medium text-gray-800 w-20">{item.label}</span>
          <div className="flex-1 h-2.5 bg-gray-100 rounded overflow-hidden">
            <div className={`h-full rounded ${item.color}`} style={{ width: `${item.pct}%` }} />
          </div>
          <span className="text-xs font-mono text-gray-700 w-10 text-right">{item.pct.toFixed(0)}%</span>
        </div>
      ))}
      <div className="text-[10px] text-gray-400 italic">
        {items.length > 0 ? items.map(i => i.desc).join(' | ') : 'No fleet data'}
      </div>
    </div>
  )
}

function fleetNarrative(d) {
  const rj = d.pct_regional || 0, nb = d.pct_narrowbody || 0, wb = d.pct_widebody || 0, gauge = d.avg_gauge || 0
  const ct = d.conn_type || ''
  if (rj == null && nb == null) return null
  if (rj >= 0.5 && (ct.includes('Up-line') || ct.includes('Down-line')))
    return 'Fortress feeder \u2014 regional jets dominate short-haul feed'
  if (rj >= 0.5 && ct.includes('Mid-Haul'))
    return 'Regional stretch \u2014 small jets serving mid-range markets (cost pressure?)'
  if (wb > 0 && ct.includes('Transcon'))
    return 'Premium transcon \u2014 widebody deployment signals high-yield strategy'
  if (nb >= 0.8 && ct.includes('Transcon'))
    return 'Frequency play \u2014 narrowbody-heavy transcon suggests schedule over gauge'
  if (gauge >= 180)
    return 'High-gauge deployment \u2014 large aircraft indicate mature demand'
  return null
}

/* ── Insight Generation ── */

function generateInsights(hub) {
  const insights = []
  const feeder = hub.feeder_regions || {}

  // Feeder dominance
  const topRegion = Object.entries(feeder).sort((a, b) => b[1] - a[1])[0]
  if (topRegion && topRegion[1] > 0.40) {
    insights.push({
      type: 'demand',
      text: `${(topRegion[1] * 100).toFixed(0)}% of domestic connecting traffic originates from the ${topRegion[0].charAt(0).toUpperCase() + topRegion[0].slice(1)} \u2014 primary role: regional consolidator`,
    })
  }

  // International per-region insights
  for (const r of (hub.international_allocation || [])) {
    const gauge = r.avg_gauge || 0
    const lf = r.load_factor || 0
    const yoy = r.seats_yoy_pct
    const cdi = r.connectivity_dependency_index

    if (gauge > 250 && lf > 0.85) {
      insights.push({
        type: 'supply',
        text: `${r.region}: ${Math.round(gauge)}-seat gauge, ${(lf * 100).toFixed(0)}% LF \u2014 heavy connecting reliance to fill widebody hulls`,
      })
    } else if (gauge < 180 && r.weekly_departures > 10) {
      insights.push({
        type: 'supply',
        text: `${r.region}: ${Math.round(gauge)}-seat NB \u2192 mix of local O&D and connecting`,
      })
    }

    if (yoy != null && yoy > 0.05 && lf > 0.75) {
      insights.push({
        type: 'demand',
        text: `${r.region} seats ${fmtYoY(yoy)} YoY, LF stable \u2192 growing into gauge successfully`,
      })
    } else if (yoy != null && yoy < -0.05) {
      insights.push({
        type: 'warning',
        text: `${r.region} seats ${fmtYoY(yoy)} YoY \u2014 capacity pullback`,
      })
    }

    // Connectivity dependency insights — CDI is z-score of intl seats per capita
    if (cdi != null && cdi > 1.0) {
      insights.push({
        type: 'supply',
        text: `${r.region}: Intl capacity exceeds local demand (CDI=${cdi.toFixed(1)}) \u2014 funnel-dependent, relies on connecting traffic`,
      })
    } else if (cdi != null && cdi < -1.0) {
      insights.push({
        type: 'demand',
        text: `${r.region}: Local metro demand supports intl capacity (CDI=${cdi.toFixed(1)}) \u2014 O&D driven`,
      })
    }
  }

  // Slot constraint
  if (hub.is_slot_constrained) {
    insights.push({
      type: 'warning',
      text: `Slot/perimeter constraints limit gauge & route tradeoffs`,
    })
  }

  return insights
}

const INSIGHT_STYLE = {
  supply: { emoji: '\uD83D\uDD35', bg: 'bg-blue-50 border-blue-200 text-blue-800' },
  demand: { emoji: '\uD83D\uDFE2', bg: 'bg-green-50 border-green-200 text-green-800' },
  warning: { emoji: '\uD83D\uDFE1', bg: 'bg-amber-50 border-amber-200 text-amber-800' },
}

/* ── Sub-components ── */

function FleetMixSummary({ mix }) {
  if (!mix) return null
  const { regional, narrowbody, widebody } = mix
  return (
    <div className="flex items-center gap-1.5 text-xs text-gray-600">
      <span>Fleet:</span>
      {narrowbody != null && <span>NB {(narrowbody * 100).toFixed(0)}%</span>}
      {regional != null && <span className="text-gray-400">|</span>}
      {regional != null && <span>RJ {(regional * 100).toFixed(0)}%</span>}
      {widebody != null && <span className="text-gray-400">|</span>}
      {widebody != null && <span>WB {(widebody * 100).toFixed(0)}%</span>}
    </div>
  )
}

function zLabel(z) {
  if (z == null) return null
  if (z >= 1.5) return { text: 'Dominant', color: 'text-red-600' }
  if (z >= 0.5) return { text: 'Above Avg', color: 'text-orange-600' }
  if (z > -0.5) return { text: 'System Avg', color: 'text-gray-500' }
  if (z > -1.5) return { text: 'Below Avg', color: 'text-blue-600' }
  return { text: 'Minimal', color: 'text-blue-800' }
}

function ConnectingShareBar({ share, shareZ }) {
  if (share == null) return null
  const pct = Math.min(100, Math.max(0, share * 100))
  const zInfo = zLabel(shareZ)
  const barColor = shareZ == null ? 'bg-indigo-500'
    : shareZ >= 1.0 ? 'bg-red-500'
    : shareZ >= 0 ? 'bg-indigo-500'
    : 'bg-blue-400'
  return (
    <HoverCard width={280} card={
      <div>
        <div className="font-semibold text-gray-900 mb-1">Connecting Share: {pct.toFixed(0)}%</div>
        <p>Percentage of this hub's passengers who are <strong>connecting</strong> (not starting or ending their trip here) vs. local O&D passengers.</p>
        {shareZ != null && (
          <p className="mt-1 text-gray-500">
            Z-score of {shareZ.toFixed(2)} vs. this carrier's other hubs — {
              shareZ >= 1.5 ? 'this hub handles far more connecting traffic than the carrier\'s average hub.'
              : shareZ >= 0.5 ? 'above-average connecting share for this carrier.'
              : shareZ > -0.5 ? 'typical connecting share for this carrier.'
              : 'below-average connecting share — more O&D-driven than the carrier\'s other hubs.'
            }
          </p>
        )}
      </div>
    }>
      <div className="flex items-center gap-2 cursor-help">
        <span className="text-xs text-gray-500">Connecting:</span>
        <div className="w-32 h-2 bg-gray-100 rounded-full overflow-hidden">
          <div className={`h-full ${barColor} rounded-full`} style={{ width: `${pct}%` }} />
        </div>
        <span className="text-sm font-semibold text-gray-800">{pct.toFixed(0)}%</span>
        {zInfo && (
          <span className={`text-[10px] font-medium ${zInfo.color}`}>
            {zInfo.text} (z={shareZ?.toFixed(1)})
          </span>
        )}
      </div>
    </HoverCard>
  )
}

function InsightBox({ insight }) {
  const style = INSIGHT_STYLE[insight.type] || INSIGHT_STYLE.supply
  return (
    <div className={`px-3 py-1.5 text-xs border rounded ${style.bg}`}>
      {style.emoji} {insight.text}
    </div>
  )
}

function ConstraintBadge({ note }) {
  if (!note) return null
  return (
    <HoverCard card={
      <div>
        <div className="font-semibold text-gray-900 mb-1">Perimeter Restricted</div>
        <p>This hub operates under a perimeter rule limiting nonstop flights beyond a certain distance (typically 1,500 mi). Airlines must use connecting strategies or exemptions to serve long-haul markets.</p>
        {note && <p className="mt-1.5 text-gray-500 italic">{note}</p>}
      </div>
    }>
      <span className="inline-flex items-center gap-1 px-2 py-0.5 text-xs font-medium bg-amber-100 text-amber-800 rounded cursor-help">
        <AlertTriangle size={12} /> Perimeter Restricted
      </span>
    </HoverCard>
  )
}

const DEMAND_ALIGNMENT_EXPLANATIONS = {
  'Network Funnel': {
    summary: 'Seat capacity far exceeds what the local metro population can fill.',
    detail: 'This hub depends on funneling connecting traffic from smaller cities to fill its flights. Airlines deploy more seats here than local O&D demand justifies, relying on hub connectivity to make routes viable.',
  },
  'O&D Anchor': {
    summary: 'Local metro demand is strong enough to support the seat capacity.',
    detail: 'The metro area generates enough origin & destination passengers to fill most flights without needing connecting traffic. These hubs are resilient — even without hub connectivity, demand would sustain service.',
  },
  'Balanced': {
    summary: 'Seat capacity is roughly proportional to metro population.',
    detail: 'A mix of local O&D and connecting traffic supports this hub. Neither purely funnel-dependent nor purely O&D-driven.',
  },
}

function DemandAlignmentBadge({ alignment, multiplier }) {
  if (!alignment) return null
  const styles = {
    'Network Funnel': 'bg-red-100 text-red-700',
    'O&D Anchor': 'bg-emerald-100 text-emerald-700',
    'Balanced': 'bg-gray-100 text-gray-600',
  }
  const style = styles[alignment] || styles['Balanced']
  const explain = DEMAND_ALIGNMENT_EXPLANATIONS[alignment] || DEMAND_ALIGNMENT_EXPLANATIONS['Balanced']
  return (
    <HoverCard width={280} card={
      <div>
        <div className="font-semibold text-gray-900 mb-1">{alignment}</div>
        <p className="font-medium">{explain.summary}</p>
        <p className="mt-1 text-gray-500">{explain.detail}</p>
        {multiplier != null && (
          <p className="mt-1.5 text-gray-400 text-[10px]">Market multiplier: {(multiplier / 1e6).toFixed(1)}M seats per million metro residents</p>
        )}
      </div>
    }>
      <span className={`inline-flex items-center px-2 py-0.5 text-xs font-medium rounded cursor-help ${style}`}>
        {alignment}
      </span>
    </HoverCard>
  )
}

function FeederCaptureDisplay({ rate, captive, total }) {
  if (rate == null) return null
  return (
    <HoverCard width={280} card={
      <div>
        <div className="font-semibold text-gray-900 mb-1">Captive Feeder Rate: {(rate * 100).toFixed(0)}%</div>
        <p>Percentage of feeder origins where this carrier is the <strong>only option</strong> connecting through this hub.</p>
        <p className="mt-1 text-gray-500">High capture = passengers have no alternative carrier at their origin, giving this airline pricing power on connecting itineraries.</p>
        {captive != null && total != null && (
          <p className="mt-1.5 text-gray-400 text-[10px]">{captive} captive origins out of {total} total feeder origins</p>
        )}
      </div>
    }>
      <span className="text-xs text-gray-600 cursor-help border-b border-dotted border-gray-400">
        Captive Feeders: <strong>{(rate * 100).toFixed(0)}%</strong>
        {captive != null && total != null && <span className="text-gray-400"> ({captive} of {total} origins)</span>}
      </span>
    </HoverCard>
  )
}

function InteractiveFeederCapture({ carrier, hub }) {
  const { data, isLoading } = useFeederDetail(carrier, hub)
  const [threshold, setThreshold] = useState(60)

  const computed = useMemo(() => {
    if (!data?.origins?.length) return null
    const t = threshold / 100
    const origins = data.origins.map(o => ({ ...o, captive: o.carrier_share >= t }))
    const totalPax = origins.reduce((s, o) => s + o.feeder_pax, 0)
    const captivePax = origins.filter(o => o.captive).reduce((s, o) => s + o.feeder_pax, 0)
    const captiveCount = origins.filter(o => o.captive).length
    const rate = totalPax > 0 ? captivePax / totalPax : 0
    return { origins, rate, captiveCount, totalCount: origins.length, captivePax, totalPax }
  }, [data, threshold])

  if (isLoading) return <span className="text-xs text-gray-400">Loading feeder detail...</span>
  if (!computed) return null

  return (
    <div className="border border-purple-100 rounded-lg bg-purple-50/30 p-3 space-y-2">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold text-gray-700">
          Captive Feeders: <span className="text-purple-700">{(computed.rate * 100).toFixed(0)}%</span>
          <span className="text-gray-400 font-normal ml-1">
            ({computed.captiveCount} of {computed.totalCount} origins)
          </span>
        </span>
      </div>
      <div className="flex items-center gap-2">
        <span className="text-[10px] text-gray-500 w-20 shrink-0">Threshold</span>
        <input
          type="range" min={30} max={90} step={5} value={threshold}
          onChange={e => setThreshold(+e.target.value)}
          className="flex-1 h-1 accent-purple-600"
        />
        <span className="text-xs font-mono text-gray-600 w-10 text-right">{threshold}%</span>
      </div>
      <p className="text-[10px] text-gray-400">
        Origin is "captive" when carrier has ≥{threshold}% of departures there.
      </p>
      <details className="group">
        <summary className="text-[10px] text-purple-600 cursor-pointer hover:text-purple-800">
          Show {computed.totalCount} feeder origins
        </summary>
        <div className="mt-1 max-h-48 overflow-y-auto">
          <table className="w-full text-[11px]">
            <thead>
              <tr className="text-gray-500 border-b border-gray-200">
                <th className="text-left py-0.5 font-medium">Origin</th>
                <th className="text-right py-0.5 font-medium">Share</th>
                <th className="text-right py-0.5 font-medium">Pax</th>
                <th className="text-center py-0.5 font-medium">Captive</th>
              </tr>
            </thead>
            <tbody>
              {computed.origins.map(o => (
                <tr key={o.origin} className={o.captive ? 'bg-purple-50' : ''}>
                  <td className="py-0.5 font-mono">{o.origin}</td>
                  <td className="text-right py-0.5">{(o.carrier_share * 100).toFixed(0)}%</td>
                  <td className="text-right py-0.5">{o.feeder_pax.toLocaleString()}</td>
                  <td className="text-center py-0.5">{o.captive ? '●' : ''}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  )
}

function CombinedHubBadge() {
  return null
}

/* ── Significance Meter ── */
// Keyed off CDI (connectivity dependency index) — the z-score of intl seats per capita.
// This is the real signal: "more intl capacity than the metro can organically fill."

const CDI_EXPLANATIONS = {
  'Funnel Dependent': {
    summary: 'International capacity far exceeds what local demand can fill.',
    detail: 'This hub deploys more international seats than its metro population would organically support. It relies on funneling domestic connecting traffic to fill international flights. Vulnerable if connecting flows shift to competing hubs.',
  },
  'O&D Supported': {
    summary: 'Local metro demand is strong enough to support international capacity.',
    detail: 'The metro area generates sufficient origin & destination international passengers. These routes would be viable even without connecting traffic — a resilient position.',
  },
  'Balanced': {
    summary: 'International capacity is roughly proportional to metro size.',
    detail: 'A mix of local O&D and connecting traffic supports international service. Neither purely funnel-dependent nor purely locally driven.',
  },
  'No Service': {
    summary: 'No international service in this region.',
    detail: 'This hub does not operate flights to this international region.',
  },
}

function SignificanceMeter({ cdi, label }) {
  if (cdi == null) return null
  let color = 'bg-gray-100 text-gray-600'
  let borderColor = 'border-gray-300'
  if (cdi > 1) {
    color = 'bg-red-100 text-red-700'
    borderColor = 'border-red-300'
  } else if (cdi < -1) {
    color = 'bg-emerald-100 text-emerald-700'
    borderColor = 'border-emerald-300'
  }

  const explain = CDI_EXPLANATIONS[label] || CDI_EXPLANATIONS['Balanced']

  return (
    <HoverCard width={280} card={
      <div>
        <div className="font-semibold text-gray-900 mb-1">{label || 'CDI'}</div>
        <p className="font-medium">{explain.summary}</p>
        <p className="mt-1 text-gray-500">{explain.detail}</p>
        <div className="mt-2 pt-1.5 border-t border-gray-100 text-[10px] text-gray-400 space-y-0.5">
          <div>CDI = z-score of (weekly intl seats / million metro residents)</div>
          <div>This region: CDI = {cdi.toFixed(2)}</div>
          <div className="flex gap-3 mt-1">
            <span><span className="inline-block w-1.5 h-1.5 rounded bg-red-500 mr-0.5" /> &gt;+1 Funnel</span>
            <span><span className="inline-block w-1.5 h-1.5 rounded bg-gray-400 mr-0.5" /> -1 to +1 Balanced</span>
            <span><span className="inline-block w-1.5 h-1.5 rounded bg-emerald-500 mr-0.5" /> &lt;-1 O&D</span>
          </div>
        </div>
      </div>
    }>
      <span
        className={`inline-flex items-center gap-1 px-1.5 py-0.5 text-[10px] font-medium rounded border cursor-help ${color} ${borderColor}`}
      >
        CDI={cdi.toFixed(1)} {label || ''}
      </span>
    </HoverCard>
  )
}

/* ── CDI Explainer ── */

function CDIExplainer({ hub, onClose }) {
  const regions = (hub.international_allocation || []).filter(r => r.connectivity_dependency_index != null)
  if (regions.length === 0) return null

  // Z-score scale: map CDI to position on a -3..+3 range
  const scaleMin = -3, scaleMax = 3
  const toPct = cdi => Math.min(100, Math.max(0, ((cdi - scaleMin) / (scaleMax - scaleMin)) * 100))

  const cdiColor = cdi => {
    if (cdi > 1) return 'bg-red-500'
    if (cdi < -1) return 'bg-emerald-500'
    return 'bg-gray-400'
  }

  const cdiLabel = cdi => {
    if (cdi > 1.5) return 'Heavily Funnel-Dependent'
    if (cdi > 1) return 'Funnel Dependent'
    if (cdi < -1.5) return 'Strong O&D'
    if (cdi < -1) return 'O&D Supported'
    return 'Balanced'
  }

  return (
    <div className="border border-gray-200 rounded-lg bg-white shadow-lg p-4 space-y-4 mt-2">
      <div className="flex items-center justify-between">
        <h4 className="text-sm font-bold text-gray-900">
          Connectivity Dependency: {hub.hub}
        </h4>
        <button onClick={onClose} className="text-gray-400 hover:text-gray-600 text-lg leading-none">&times;</button>
      </div>

      <p className="text-xs text-gray-500">
        CDI measures whether a hub pushes more international seat capacity than its metro can organically fill.
        It's the <strong>z-score</strong> of (weekly intl seats / million metro residents) across all hub-regions in the quarter.
        Positive = funnel-dependent (needs connecting traffic), negative = local O&D supports the capacity.
      </p>

      {/* Z-score scale visualization */}
      <div>
        <div className="text-[10px] font-semibold text-gray-500 uppercase tracking-wide mb-2">
          CDI Scale by Region
        </div>

        {/* Scale bar with zones */}
        <div className="relative h-6 mb-1 rounded overflow-hidden flex">
          <div className="flex-1 bg-emerald-100" title="O&D Supported (CDI < -1)" />
          <div className="flex-1 bg-gray-100" title="Balanced (-1 to +1)" />
          <div className="flex-1 bg-red-100" title="Funnel Dependent (CDI > +1)" />
        </div>
        <div className="flex justify-between text-[9px] text-gray-400 mb-3">
          <span>-3 (O&D)</span>
          <span>-1</span>
          <span>0</span>
          <span>+1</span>
          <span>+3 (Funnel)</span>
        </div>

        {/* Region markers on the scale */}
        <div className="space-y-2">
          {regions.sort((a, b) => (b.connectivity_dependency_index || 0) - (a.connectivity_dependency_index || 0)).map((r, i) => {
            const cdi = r.connectivity_dependency_index
            const pct = toPct(cdi)
            return (
              <div key={i} className="space-y-0.5">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-gray-700">{r.region}</span>
                  <span className={`font-mono text-xs ${
                    cdi > 1 ? 'text-red-600' : cdi < -1 ? 'text-emerald-600' : 'text-gray-600'
                  }`}>
                    CDI={cdi.toFixed(2)}
                    <span className="ml-1 text-gray-400">({cdiLabel(cdi)})</span>
                  </span>
                </div>
                <div className="relative h-3 bg-gray-100 rounded overflow-hidden">
                  {/* Center line at CDI=0 */}
                  <div className="absolute top-0 bottom-0 w-px bg-gray-300" style={{ left: `${toPct(0)}%` }} />
                  {/* Threshold lines at ±1 */}
                  <div className="absolute top-0 bottom-0 w-px bg-gray-300 opacity-50" style={{ left: `${toPct(-1)}%` }} />
                  <div className="absolute top-0 bottom-0 w-px bg-gray-300 opacity-50" style={{ left: `${toPct(1)}%` }} />
                  {/* Marker */}
                  <div
                    className={`absolute top-0 h-full w-2 rounded ${cdiColor(cdi)}`}
                    style={{ left: `calc(${pct}% - 4px)` }}
                    title={`${r.region}: CDI=${cdi.toFixed(2)}`}
                  />
                </div>
              </div>
            )
          })}
        </div>
      </div>

      {/* Breakdown table */}
      <div>
        <div className="text-[10px] font-semibold text-gray-500 uppercase tracking-wide mb-1">
          Formula Breakdown
        </div>
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-gray-200 text-gray-500">
              <th className="text-left py-1 font-medium">Region</th>
              <th className="text-right py-1 font-medium">Intl Wkly Seats</th>
              <th className="text-right py-1 font-medium">Seats/M pop</th>
              <th className="text-right py-1 font-medium">CDI</th>
            </tr>
          </thead>
          <tbody>
            {regions.sort((a, b) => (b.connectivity_dependency_index || 0) - (a.connectivity_dependency_index || 0)).map((r, i) => (
              <tr key={i} className="border-b border-gray-100">
                <td className="py-1 text-gray-700">{r.region}</td>
                <td className="py-1 text-right font-mono text-gray-600">
                  {r.weekly_seats != null
                    ? fmtNum(Math.round(r.weekly_seats))
                    : '\u2014'}
                </td>
                <td className="py-1 text-right font-mono text-gray-600">
                  {r.local_demand_ratio != null ? fmtNum(Math.round(r.local_demand_ratio)) : '\u2014'}
                </td>
                <td className={`py-1 text-right font-mono font-medium ${
                  r.connectivity_dependency_index > 1 ? 'text-red-600' :
                  r.connectivity_dependency_index < -1 ? 'text-emerald-600' : 'text-gray-600'
                }`}>
                  {r.connectivity_dependency_index.toFixed(2)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Legend */}
      <div className="flex flex-wrap gap-3 pt-2 border-t border-gray-100 text-[10px] text-gray-500">
        <span><span className="inline-block w-2 h-2 rounded bg-red-500 mr-1" />CDI &gt; +1: Funnel-dependent — intl capacity exceeds local demand</span>
        <span><span className="inline-block w-2 h-2 rounded bg-emerald-500 mr-1" />CDI &lt; -1: O&D supported — local metro fills the capacity</span>
        <span><span className="inline-block w-2 h-2 rounded bg-gray-400 mr-1" />Balanced — roughly in line with metro size</span>
      </div>
    </div>
  )
}

/* ── Strategy Badge ── */

function getHubStrategy(cdi, localRatio) {
  if (cdi == null) return null
  // CDI = z-score of (intl seats / MSA pop). High CDI = more capacity than local demand.
  if (cdi > 1) return 'Connecting Funnel'       // Intl capacity far exceeds local demand
  if (cdi < -1) return 'Local Gateway'           // Metro demand supports the capacity
  if (localRatio != null && localRatio < 100) return 'Domestic/Regional Focus'
  return 'Balanced Hub'
}

const STRATEGY_STYLE = {
  'Connecting Funnel': 'bg-red-100 text-red-800 border-red-300',
  'Local Gateway': 'bg-emerald-100 text-emerald-800 border-emerald-300',
  'Domestic/Regional Focus': 'bg-teal-100 text-teal-800 border-teal-300',
  'Balanced Hub': 'bg-gray-100 text-gray-700 border-gray-300',
}

function StrategyBadge({ strategy }) {
  if (!strategy) return null
  const style = STRATEGY_STYLE[strategy] || STRATEGY_STYLE['Balanced Hub']
  return (
    <span className={`inline-flex items-center px-2 py-0.5 text-xs font-medium rounded border ${style}`}>
      {strategy}
    </span>
  )
}

/* ── Connectivity Route Mini Map ── */

function ConnRouteMiniMap({ carrier, hub, connType }) {
  const { data, isLoading } = useConnRoutes(carrier, hub, connType)
  const containerRef = useRef(null)
  const mapRef = useRef(null)
  const overlayRef = useRef(null)
  const mapReady = useRef(false)
  const pendingData = useRef(null)
  const hoveredRoute = useRef(null)

  const color = hexToRgb(CARRIER_COLORS_HEX[carrier])

  const updateLayers = useCallback((routeData, hoveredLabel) => {
    if (!overlayRef.current || !routeData || !routeData.routes?.length) return

    const maxPax = Math.max(...routeData.routes.map(r => r.passengers), 1)
    const hubLat = routeData.hub_lat
    const hubLng = routeData.hub_lng
    if (hubLat == null || hubLng == null) return

    const arcData = []
    for (const r of routeData.routes) {
      const routeId = `${r.origin}-${hub}-${r.destination}`
      const lbl = `${r.origin} → ${hub} → ${r.destination} | ${(r.passengers / 1000).toFixed(0)}K pax | ${r.circuity}×`
      arcData.push({ source: [r.origin_lng, r.origin_lat], target: [hubLng, hubLat], passengers: r.passengers, label: lbl, routeId })
      arcData.push({ source: [hubLng, hubLat], target: [r.dest_lng, r.dest_lat], passengers: r.passengers, label: lbl, routeId })
    }

    const hasHover = !!hoveredLabel

    const airports = new Map()
    airports.set(hub, { lng: hubLng, lat: hubLat, isHub: true, routeId: null })
    for (const r of routeData.routes) {
      const routeId = `${r.origin}-${hub}-${r.destination}`
      if (!airports.has(r.origin)) airports.set(r.origin, { lng: r.origin_lng, lat: r.origin_lat, isHub: false, routeId })
      if (!airports.has(r.destination)) airports.set(r.destination, { lng: r.dest_lng, lat: r.dest_lat, isHub: false, routeId })
    }

    const layers = [
      new ArcLayer({
        id: 'conn-arcs',
        data: arcData,
        getSourcePosition: d => d.source,
        getTargetPosition: d => d.target,
        getSourceColor: d => hasHover && d.routeId !== hoveredLabel ? [...color, 30] : [...color, 180],
        getTargetColor: d => hasHover && d.routeId !== hoveredLabel ? [...color, 20] : [...color, 100],
        getWidth: d => {
          const base = 1 + (d.passengers / maxPax) * 4
          if (hasHover && d.routeId === hoveredLabel) return base * 1.5
          return base
        },
        pickable: true,
        onHover: ({ object }) => {
          const newId = object?.routeId || null
          if (newId !== hoveredRoute.current) {
            hoveredRoute.current = newId
            updateLayers(routeData, newId)
          }
        },
        updateTriggers: {
          getSourceColor: [hoveredLabel],
          getTargetColor: [hoveredLabel],
          getWidth: [hoveredLabel],
        },
      }),
      new ScatterplotLayer({
        id: 'conn-dots',
        data: Array.from(airports.entries()).map(([code, v]) => ({ code, ...v })),
        getPosition: d => [d.lng, d.lat],
        getRadius: d => d.isHub ? 8000 : 4000,
        getFillColor: d => {
          if (d.isHub) return [...color, 255]
          if (hasHover && d.routeId !== hoveredLabel) return [...color, 30]
          return [...color, 150]
        },
        radiusMinPixels: 3,
        radiusMaxPixels: 12,
        pickable: true,
        updateTriggers: {
          getFillColor: [hoveredLabel],
        },
      }),
    ]

    overlayRef.current.setProps({ layers })
  }, [hub, color])

  // Init map once on mount
  useEffect(() => {
    if (!containerRef.current) return

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: CONN_MAP_STYLE,
      center: [-98, 39],
      zoom: 3.2,
      attributionControl: false,
    })

    const overlay = new MapboxOverlay({
      interleaved: false,
      getTooltip: ({ object }) => {
        if (!object) return null
        return { html: `<div style="font-size:11px;padding:4px 8px">${object.label || object.code || ''}</div>` }
      },
    })

    map.on('load', () => {
      map.addControl(overlay)
      overlayRef.current = overlay
      mapReady.current = true
      // If data arrived before map loaded, render now
      if (pendingData.current) {
        const pd = pendingData.current
        pendingData.current = null
        map.flyTo({ center: [pd.hub_lng, pd.hub_lat], zoom: 3.8, duration: 800 })
        updateLayers(pd)
      }
    })

    mapRef.current = map

    return () => {
      map.remove()
      mapRef.current = null
      overlayRef.current = null
      mapReady.current = false
    }
  }, [updateLayers])

  // When data arrives, render layers (or queue if map not ready)
  useEffect(() => {
    if (!data || !data.hub_lat) return
    if (mapReady.current && mapRef.current) {
      mapRef.current.flyTo({ center: [data.hub_lng, data.hub_lat], zoom: 3.8, duration: 800 })
      updateLayers(data)
    } else {
      pendingData.current = data
    }
  }, [data, updateLayers])

  if (isLoading) {
    return <div className="h-[300px] flex items-center justify-center text-sm text-gray-500">Loading route map...</div>
  }

  if (data && data.routes.length === 0) {
    return <div className="h-[100px] flex items-center justify-center text-sm text-gray-400">No routes found for this connection type</div>
  }

  return (
    <div className="space-y-1">
      <div ref={containerRef} className="w-full h-[300px] rounded border border-gray-200" />
      {data && (
        <div className="text-[10px] text-gray-500 flex gap-3">
          <span>Showing top {data.routes.length} of {data.total_routes} routes</span>
          <span>{fmtPax(data.total_pax)} total pax</span>
        </div>
      )}
    </div>
  )
}

/* ── Hub Card (single airline view) ── */

function HubIntensityCard({ hub, carrier }) {
  const [expanded, setExpanded] = useState(false)
  const [expandedConnType, setExpandedConnType] = useState(null)
  const [expandedFleetRow, setExpandedFleetRow] = useState(null) // conn_type or region name
  const [showCDI, setShowCDI] = useState(false)
  const insights = useMemo(() => generateInsights(hub), [hub])

  // Load hub detail data (rivals, connecting diversion, metro, trends) only when expanded
  const { data: hubDetail } = useHubDetail(expanded ? hub.hub : null, expanded ? carrier : null)

  const isPerimeter = hub.constraint_note && /perimeter rule[^.]*(?!No )/i.test(hub.constraint_note) && !/No perimeter/i.test(hub.constraint_note)

  return (
    <div className="border border-gray-200 rounded-lg bg-white shadow-sm">
      {/* Header */}
      <button
        className="w-full px-4 py-3 flex items-center justify-between hover:bg-gray-50 transition-colors"
        onClick={() => setExpanded(!expanded)}
      >
        <div className="flex items-center gap-3">
          {expanded ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
          <div className="text-left">
            <div className="flex items-center gap-2">
              <span className="text-lg font-bold text-gray-900">{hub.hub}</span>
              <span className="text-xs text-gray-500">#{hub.hub_rank} Hub</span>
              {hub.archetype && <ArchetypeBadge archetype={hub.archetype} />}
              {hub.demand_alignment && <DemandAlignmentBadge alignment={hub.demand_alignment} multiplier={hub.market_multiplier} />}
              {hub.composite_score != null && (
                <span className="text-xs text-gray-500">Score {hub.composite_score.toFixed(1)}</span>
              )}
              {hub.avg_gauge != null && (
                <span className="text-xs text-gray-500">Gauge {Math.round(hub.avg_gauge)}</span>
              )}
              {hub.fleet_age != null && (
                <span className={`text-xs ${hub.fleet_age <= 8 ? 'text-green-600' : hub.fleet_age <= 15 ? 'text-gray-500' : 'text-amber-600'}`}>
                  Fleet {hub.fleet_age.toFixed(1)}yr
                </span>
              )}
              {isPerimeter && <ConstraintBadge note={hub.constraint_note} />}
              {hub.is_slot_constrained && !isPerimeter && (
                <span className="inline-flex items-center gap-1 px-2 py-0.5 text-xs font-medium bg-orange-100 text-orange-800 rounded">
                  Slot Controlled
                </span>
              )}
            </div>
            <div className="flex items-center gap-4 mt-1">
              <ConnectingShareBar share={hub.connecting_share} shareZ={hub.connecting_share_z} />
              <FleetMixSummary mix={hub.fleet_mix} />
            </div>
            {(hub.feeder_capture_rate != null || hub.demand_alignment) && (
              <div className="flex items-center gap-3 mt-1">
                <FeederCaptureDisplay rate={hub.feeder_capture_rate} captive={hub.captive_feeder_count} total={hub.total_feeder_count} />
                <CombinedHubBadge
                  captureRate={hub.feeder_capture_rate}
                  avgCircuity={(() => {
                    const rows = (hub.domestic_connectivity || []).filter(d => d.avg_circuity != null && d.quarterly_pax > 0)
                    const totalPax = rows.reduce((s, d) => s + d.quarterly_pax, 0)
                    return totalPax > 0
                      ? rows.reduce((s, d) => s + d.avg_circuity * d.quarterly_pax, 0) / totalPax
                      : null
                  })()}
                />
              </div>
            )}
          </div>
        </div>
        <div className="text-right text-xs text-gray-500">
          {hub.total_connecting_pax > 0 && <div>{fmtPax(hub.total_connecting_pax)} connecting pax</div>}
          {hub.international_allocation?.length > 0 && (
            <div>{hub.international_allocation.length} intl region{hub.international_allocation.length > 1 ? 's' : ''}</div>
          )}
        </div>
      </button>

      {expanded && (
        <div className="px-4 pb-4 space-y-4">
          {/* Executive Summary — expandable */}
          {hub.summary && (() => {
            const hasInsights = hub.summary.insights?.length > 0
            return (
              <div className="border-b border-gray-100 pb-2">
                <button
                  className="flex items-center gap-2 w-full text-left"
                  onClick={() => setExpandedConnType(expandedConnType === '_summary' ? null : '_summary')}
                >
                  {expandedConnType === '_summary' ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                  <span className="text-sm font-semibold text-gray-900">{hub.summary.headline}</span>
                  {hasInsights && <span className="text-[10px] text-gray-400">{hub.summary.insights.length} insights</span>}
                </button>
                {expandedConnType === '_summary' && hasInsights && (() => {
                  const grouped = {}
                  hub.summary.insights.forEach(i => {
                    const cat = i.category
                    if (!grouped[cat]) grouped[cat] = []
                    grouped[cat].push(i)
                  })
                  const sentimentIcon = s => s === 'positive' ? '↑' : s === 'warning' ? '↓' : '·'
                  const sentimentColor = s => s === 'positive' ? 'text-green-600' : s === 'warning' ? 'text-amber-600' : 'text-gray-500'
                  const catLabel = c => ({ domestic: 'Domestic', constraint: 'Constraints' }[c] || c)
                  return (
                    <div className="mt-2 ml-5 space-y-1.5">
                      {Object.entries(grouped).map(([cat, items]) => (
                        <div key={cat} className="flex gap-2">
                          <span className="text-[10px] font-semibold text-gray-400 uppercase w-24 shrink-0 pt-0.5 text-right">{catLabel(cat)}</span>
                          <div className="flex-1 space-y-0.5">
                            {items.map((item, j) => (
                              <div key={j} className={`text-xs ${sentimentColor(item.sentiment)}`}>
                                <span className="font-medium mr-1">{sentimentIcon(item.sentiment)}</span>
                                {item.text}
                              </div>
                            ))}
                          </div>
                        </div>
                      ))}
                    </div>
                  )
                })()}
              </div>
            )
          })()}

          {/* Fleet Age Summary */}
          {(hub.fleet_age != null || hub.domestic_fleet_age != null || Object.keys(hub.intl_region_fleet_age || {}).length > 0) && (
            <div className="bg-gray-50 border border-gray-200 rounded-lg p-3">
              <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-2">Fleet Age Profile</h4>
              <div className="flex flex-wrap gap-4">
                {hub.fleet_age != null && (
                  <div>
                    <div className="text-[10px] text-gray-500 uppercase">Overall</div>
                    <div className={`text-sm font-bold ${hub.fleet_age <= 8 ? 'text-green-600' : hub.fleet_age <= 15 ? 'text-gray-700' : 'text-amber-600'}`}>
                      {hub.fleet_age.toFixed(1)} yr
                    </div>
                  </div>
                )}
                {hub.domestic_fleet_age != null && (
                  <div>
                    <div className="text-[10px] text-gray-500 uppercase">Domestic</div>
                    <div className={`text-sm font-bold ${hub.domestic_fleet_age <= 8 ? 'text-green-600' : hub.domestic_fleet_age <= 15 ? 'text-gray-700' : 'text-amber-600'}`}>
                      {hub.domestic_fleet_age.toFixed(1)} yr
                    </div>
                  </div>
                )}
                {Object.entries(hub.intl_region_fleet_age || {}).sort((a, b) => a[1] - b[1]).map(([region, age]) => {
                  const displayName = {
                    transatlantic: 'Transatlantic', transpacific: 'Transpacific',
                    mexico: 'Mexico', caribbean_central_am: 'Caribbean', south_america: 'S. America', canada: 'Canada'
                  }[region] || region
                  return (
                    <div key={region}>
                      <div className="text-[10px] text-gray-500 uppercase">{displayName}</div>
                      <div className={`text-sm font-bold ${age <= 8 ? 'text-green-600' : age <= 15 ? 'text-gray-700' : 'text-amber-600'}`}>
                        {age.toFixed(1)} yr
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          {/* Section 1: Domestic Connectivity */}
          {hub.domestic_connectivity?.length > 0 && (
            <div>
              <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-2">
                Domestic Connectivity (DB1C)
              </h4>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-gray-200 text-gray-500 text-xs">
                      <th className="text-left py-1.5 font-medium">Type</th>
                      <th className="text-right py-1.5 font-medium">Qtr Pax</th>
                      <th className="text-left py-1.5 font-medium pl-4">Top Feeder</th>
                      <th className="text-center py-1.5 font-medium">Fleet Mix</th>
                      <th className="text-right py-1.5 font-medium">Flow Efficiency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {hub.domestic_connectivity.map((d, i) => {
                      const fe = flowEfficiency(d.avg_circuity)
                      const isMapOpen = expandedConnType === d.conn_type
                      const narrative = fleetNarrative(d)
                      return (
                      <React.Fragment key={i}>
                      <tr
                        className="border-b border-gray-100 cursor-pointer hover:bg-indigo-50/50 transition-colors"
                        onClick={() => setExpandedConnType(isMapOpen ? null : d.conn_type)}
                      >
                        <td className="py-1.5 text-gray-800">
                          {d.conn_type}
                          <span className="ml-1 text-[10px] text-indigo-400">{isMapOpen ? '▼' : '▶'} map</span>
                          {narrative && (
                            <div className="text-[10px] italic text-gray-400 mt-0.5">{narrative}</div>
                          )}
                        </td>
                        <td className="py-1.5 text-right font-mono text-gray-800">{fmtPax(d.quarterly_pax)}</td>
                        <td className="py-1.5 pl-4 text-gray-600">{d.top_feeder_region || '\u2014'}</td>
                        <td className="py-1.5 text-center">
                          <FleetMixBar d={d} onClick={(e) => {
                            e.stopPropagation()
                            setExpandedFleetRow(expandedFleetRow === d.conn_type ? null : d.conn_type)
                          }} />
                        </td>
                        <td className={`py-1.5 text-right text-xs font-medium ${fe.color}`}>{fe.label}</td>
                      </tr>
                      {expandedFleetRow === d.conn_type && (
                        <tr>
                          <td colSpan={5} className="py-2 px-2">
                            <FleetMixDetail d={d} />
                          </td>
                        </tr>
                      )}
                      {isMapOpen && (
                        <tr>
                          <td colSpan={5} className="py-2">
                            <ConnRouteMiniMap carrier={carrier} hub={hub.hub} connType={d.conn_type} />
                          </td>
                        </tr>
                      )}
                      </React.Fragment>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Section 2: International Allocation */}
          {hub.international_allocation?.length > 0 && (
            <div>
              <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-2">
                International Strategic Allocation (T100)
              </h4>
              <div className="overflow-x-auto">
                <table className="w-full text-sm">
                  <thead>
                    <tr className="border-b border-gray-200 text-gray-500 text-xs">
                      <th className="text-left py-1.5 font-medium">Region</th>
                      <th className="text-right py-1.5 font-medium">Wkly Seats</th>
                      <th className="text-right py-1.5 font-medium">Share</th>
                      <th className="text-right py-1.5 font-medium">Gauge</th>
                      <th className="text-right py-1.5 font-medium">
                        CDI
                        <span className="ml-1 text-[10px] text-indigo-500 font-normal cursor-pointer" onClick={(e) => { e.stopPropagation(); setShowCDI(!showCDI) }}>
                          ({showCDI ? 'hide' : 'explain'})
                        </span>
                      </th>
                      <th className="text-right py-1.5 font-medium">LF</th>
                      <th className="text-right py-1.5 font-medium">Fleet Age</th>
                      <th className="text-right py-1.5 font-medium">YoY</th>
                    </tr>
                  </thead>
                  <tbody>
                    {hub.international_allocation.map((r, i) => {
                      const fleetKey = `intl_${r.region}`
                      const isFleetOpen = expandedFleetRow === fleetKey
                      return (
                      <React.Fragment key={i}>
                      <tr className="border-b border-gray-100 cursor-pointer hover:bg-blue-50/50 transition-colors"
                        onClick={() => setExpandedFleetRow(isFleetOpen ? null : fleetKey)}
                      >
                        <td className="py-1.5 text-gray-800">
                          {r.region}
                          {r.top_aircraft?.length > 0 && (
                            <span className="ml-1 text-[10px] text-indigo-400">{isFleetOpen ? '▼' : '▶'} fleet</span>
                          )}
                        </td>
                        <td className="py-1.5 text-right font-mono text-gray-800">{fmtNum(r.weekly_seats)}</td>
                        <td className="py-1.5 text-right font-mono text-gray-600">{fmtPct(r.seat_share)}</td>
                        <td className="py-1.5 text-right font-mono text-gray-600">{r.avg_gauge != null ? Math.round(r.avg_gauge) : '\u2014'}</td>
                        <td className="py-1.5 text-right"
                          onClick={(e) => { e.stopPropagation(); setShowCDI(!showCDI) }}
                        >
                          <SignificanceMeter cdi={r.connectivity_dependency_index} label={r.significance_label} />
                        </td>
                        <td className="py-1.5 text-right font-mono text-gray-600">{fmtPct(r.load_factor)}</td>
                        <td className={`py-1.5 text-right font-mono ${
                          r.fleet_age == null ? 'text-gray-400' :
                          r.fleet_age <= 8 ? 'text-green-600' :
                          r.fleet_age <= 15 ? 'text-gray-700' : 'text-amber-600'
                        }`}>
                          {r.fleet_age != null ? `${r.fleet_age.toFixed(1)}yr` : '\u2014'}
                        </td>
                        <td className={`py-1.5 text-right font-mono ${
                          r.seats_yoy_pct == null ? 'text-gray-400' :
                          r.seats_yoy_pct > 0 ? 'text-green-600' : 'text-red-500'
                        }`}>
                          {fmtYoY(r.seats_yoy_pct)}
                        </td>
                      </tr>
                      {isFleetOpen && r.top_aircraft?.length > 0 && (
                        <tr>
                          <td colSpan={8} className="py-2 px-2">
                            <div className="bg-gray-50 border border-gray-200 rounded-lg p-3 space-y-2">
                              <span className="text-xs font-semibold text-gray-700">Aircraft on {r.region} routes</span>
                              {r.top_aircraft.map((a, j) => (
                                <div key={j} className="flex items-center gap-2">
                                  <Plane size={12} className="text-gray-400 shrink-0" />
                                  <span className="text-xs text-gray-800 flex-1">{a.desc}</span>
                                  <div className="w-24 h-2.5 bg-gray-100 rounded overflow-hidden">
                                    <div className="h-full rounded bg-blue-500" style={{ width: `${a.pct * 100}%` }} />
                                  </div>
                                  <span className="text-xs font-mono text-gray-700 w-10 text-right">{(a.pct * 100).toFixed(0)}%</span>
                                </div>
                              ))}
                            </div>
                          </td>
                        </tr>
                      )}
                      </React.Fragment>
                    )})}
                  </tbody>
                </table>
              </div>

              {/* CDI Explainer */}
              {showCDI && (
                <CDIExplainer hub={hub} onClose={() => setShowCDI(false)} />
              )}
            </div>
          )}

          {/* Section 3: Top Connecting Routes — expandable */}
          {hub.top_connecting_routes?.length > 0 && (
            <div>
              <button
                className="flex items-center gap-2 w-full text-left"
                onClick={() => setExpandedFleetRow(expandedFleetRow === '_top_routes' ? null : '_top_routes')}
              >
                {expandedFleetRow === '_top_routes' ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                <span className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
                  Top Connecting Itineraries
                </span>
                <span className="text-[10px] text-gray-400">{hub.top_connecting_routes.length}</span>
              </button>
              {expandedFleetRow === '_top_routes' && (
                <div className="overflow-x-auto mt-2">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-gray-200 text-gray-500 text-xs">
                        <th className="text-left py-1.5 font-medium">#</th>
                        <th className="text-left py-1.5 font-medium">Itinerary</th>
                        <th className="text-right py-1.5 font-medium">Qtr Pax</th>
                      </tr>
                    </thead>
                    <tbody>
                      {hub.top_connecting_routes.map((r, i) => (
                        <tr key={i} className="border-b border-gray-100">
                          <td className="py-1 text-gray-400 text-xs">{i + 1}</td>
                          <td className="py-1 font-mono text-gray-800">{r.itinerary}</td>
                          <td className="py-1 text-right font-mono text-gray-800">{fmtPax(r.passengers)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {/* Constraints */}
          {hub.is_slot_constrained && hub.constraint_note && (
            <div className="px-3 py-2 bg-amber-50 border border-amber-200 rounded text-xs text-amber-800">
              <AlertTriangle size={12} className="inline mr-1" />
              <strong>Constraints:</strong> {hub.constraint_note}
            </div>
          )}

          {/* ── Sections from Hub Strength (competitive, metro, trends) ── */}
          {hubDetail && (
            <>
              {/* Metro Economics */}
              {(hubDetail.current?.population || hubDetail.current?.personal_income) && (
                <div className="p-3 bg-gray-50 rounded-lg border border-gray-200">
                  <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-2">Metro Economics</h4>
                  <div className="flex gap-6 text-sm text-gray-600">
                    {hubDetail.current?.population && (
                      <span>Population: <strong>{fmtNum(hubDetail.current.population)}</strong></span>
                    )}
                    {hubDetail.current?.personal_income && (
                      <span>Personal Income: <strong>${fmtNum(hubDetail.current.personal_income / 1e6)}M</strong></span>
                    )}
                    {hubDetail.cbsa_name && (
                      <span className="text-gray-400">{hubDetail.cbsa_name}</span>
                    )}
                  </div>
                </div>
              )}

              {/* Competitive Landscape */}
              {hubDetail.rivals?.length > 0 && (
                <div>
                  <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-2">
                    Competitive Landscape (CBSA)
                  </h4>
                  <div className="overflow-auto max-h-[280px]">
                    <table className="w-full text-xs">
                      <thead className="sticky top-0 bg-white">
                        <tr className="text-gray-500 border-b border-gray-200">
                          <th className="text-left py-1.5 font-medium">Carrier</th>
                          <th className="text-right py-1.5 font-medium">Seat Share</th>
                          <th className="text-right py-1.5 font-medium">YoY</th>
                          <th className="text-right py-1.5 font-medium">Seats</th>
                          <th className="text-right py-1.5 font-medium">Conn. Pax</th>
                        </tr>
                      </thead>
                      <tbody>
                        {hubDetail.rivals.map(r => (
                          <tr
                            key={r.carrier}
                            className={`border-b border-gray-50 ${r.is_selected ? 'bg-blue-50 font-semibold' : ''}`}
                          >
                            <td className="py-1.5 text-left">
                              <span className={r.is_selected ? 'text-blue-700' : 'text-gray-800'}>{r.carrier}</span>
                              {r.carrier_name && (
                                <span className="ml-1 text-gray-400 text-[10px]">{r.carrier_name}</span>
                              )}
                            </td>
                            <td className="py-1.5 text-right">{fmtPct(r.seat_share)}</td>
                            <td className={`py-1.5 text-right ${
                              r.share_delta_yoy > 0 ? 'text-green-600' : r.share_delta_yoy < 0 ? 'text-red-500' : 'text-gray-400'
                            }`}>
                              {r.share_delta_yoy != null ? ((r.share_delta_yoy >= 0 ? '+' : '') + (r.share_delta_yoy * 100).toFixed(1) + 'pp') : '\u2014'}
                            </td>
                            <td className="py-1.5 text-right text-gray-600">{fmtNum(r.total_seats)}</td>
                            <td className="py-1.5 text-right text-gray-600">{fmtNum(r.connecting_pax)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Connecting Traffic Competition — expandable */}
              {hubDetail.connecting_diversion?.length > 0 && (
                <div>
                  <button
                    className="flex items-center gap-2 w-full text-left"
                    onClick={() => setExpandedFleetRow(expandedFleetRow === '_conn_comp' ? null : '_conn_comp')}
                  >
                    {expandedFleetRow === '_conn_comp' ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                    <span className="text-xs font-semibold text-gray-500 uppercase tracking-wide">
                      Connecting Traffic Competition
                    </span>
                    <span className="text-[10px] text-gray-400">{hubDetail.connecting_diversion.length} rivals</span>
                  </button>
                  {expandedFleetRow === '_conn_comp' && (
                    <div className="mt-2">
                      <p className="text-[10px] text-gray-400 mb-2">
                        Rival carrier-hub pairs handling the same O-D markets this hub connects
                      </p>
                      <table className="w-full text-xs">
                        <thead>
                          <tr className="text-gray-500 border-b border-gray-200">
                            <th className="text-left py-1.5 font-medium">Carrier</th>
                            <th className="text-center py-1.5 font-medium">Hub</th>
                            <th className="text-right py-1.5 font-medium">Passengers</th>
                            <th className="text-right py-1.5 font-medium">Overlap Routes</th>
                            <th className="text-right py-1.5 font-medium">Pax Ratio</th>
                          </tr>
                        </thead>
                        <tbody>
                          {hubDetail.connecting_diversion.map((d, i) => (
                            <tr key={i} className="border-b border-gray-50 hover:bg-gray-50">
                              <td className="py-1.5 text-left">
                                <span className="font-medium text-gray-800">{d.carrier}</span>
                                {d.carrier_name && (
                                  <span className="ml-1 text-gray-400 text-[10px]">{d.carrier_name}</span>
                                )}
                              </td>
                              <td className="py-1.5 text-center">
                                <span className="inline-block bg-gray-100 text-gray-700 px-1.5 py-0.5 rounded text-[10px] font-semibold">
                                  {d.hub}
                                </span>
                              </td>
                              <td className="py-1.5 text-right text-gray-600">{fmtNum(d.passengers)}</td>
                              <td className="py-1.5 text-right text-gray-600">{d.overlapping_routes}</td>
                              <td className="py-1.5 text-right">
                                <span className={`font-medium ${
                                  d.pax_ratio > 1 ? 'text-red-500' : d.pax_ratio > 0.5 ? 'text-amber-600' : 'text-green-600'
                                }`}>
                                  {d.pax_ratio != null ? d.pax_ratio.toFixed(2) + 'x' : '\u2014'}
                                </span>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}

              {/* Quarterly Trend */}
              {hubDetail.time_series?.length > 1 && (
                <div>
                  <h4 className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-2">
                    Quarterly Trend
                  </h4>
                  <ResponsiveContainer width="100%" height={200}>
                    <LineChart data={hubDetail.time_series.map(d => ({
                      label: `${d.year} Q${d.quarter}`,
                      conn_pax: d.connecting_pax,
                      seats: d.total_seats,
                      lf: d.load_factor != null ? d.load_factor * 100 : null,
                    }))}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="label" tick={{ fontSize: 10 }} angle={-30} textAnchor="end" height={45} />
                      <YAxis yAxisId="left" tick={{ fontSize: 10 }} />
                      <YAxis yAxisId="right" orientation="right" domain={[60, 100]} tick={{ fontSize: 10 }} />
                      <Tooltip formatter={(v, name) => {
                        if (name === 'Load Factor') return v != null ? v.toFixed(1) + '%' : '\u2014'
                        return v != null ? Math.round(v).toLocaleString() : '\u2014'
                      }} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Line yAxisId="left" type="monotone" dataKey="conn_pax" stroke="#6366f1" strokeWidth={2} dot={{ r: 2 }} name="Connecting Pax" connectNulls />
                      <Line yAxisId="left" type="monotone" dataKey="seats" stroke="#94a3b8" strokeWidth={1.5} strokeDasharray="4 3" dot={false} name="Seats" connectNulls />
                      <Line yAxisId="right" type="monotone" dataKey="lf" stroke="#10b981" strokeWidth={1.5} dot={false} name="Load Factor" connectNulls />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  )
}

/* ── Competitive Benchmark View ── */

function CompetitiveBenchmark({ data }) {
  if (!data || !data.carriers?.length) return null

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-3">
        <h3 className="text-lg font-bold text-gray-900">Competitive Benchmark: {data.hub}</h3>
        {data.is_slot_constrained && (
          <span className="px-2 py-0.5 text-xs font-medium bg-orange-100 text-orange-800 rounded">
            Slot Constrained
          </span>
        )}
      </div>

      {/* Summary table */}
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-gray-200 text-gray-500 text-xs">
              <th className="text-left py-2 font-medium">Metric</th>
              {data.carriers.map(c => (
                <th key={c.carrier} className="text-right py-2 font-medium">{c.carrier_name || c.carrier}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 text-gray-600">Intl Seat Share at Hub</td>
              {data.carriers.map(c => (
                <td key={c.carrier} className="py-1.5 text-right font-mono text-gray-800">
                  {fmtPct(c.intl_seat_share_at_hub)}
                </td>
              ))}
            </tr>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 text-gray-600">Primary Intl Focus</td>
              {data.carriers.map(c => (
                <td key={c.carrier} className="py-1.5 text-right text-gray-800">
                  {c.primary_intl_focus || '\u2014'}
                </td>
              ))}
            </tr>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 text-gray-600">Widebody Daily Deps</td>
              {data.carriers.map(c => (
                <td key={c.carrier} className="py-1.5 text-right font-mono text-gray-800">
                  {c.widebody_daily_deps?.toFixed(1) || '\u2014'}
                </td>
              ))}
            </tr>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 text-gray-600">Connecting Share</td>
              {data.carriers.map(c => {
                const zi = zLabel(c.connecting_share_z)
                return (
                  <td key={c.carrier} className="py-1.5 text-right text-gray-800">
                    <span className="font-mono">{fmtPct(c.connecting_share)}</span>
                    {zi && (
                      <span className={`ml-1.5 text-[10px] font-medium ${zi.color}`}
                        title={`Z-score within ${c.carrier}'s system: ${c.connecting_share_z?.toFixed(2)}`}>
                        {zi.text}
                      </span>
                    )}
                  </td>
                )
              })}
            </tr>
            <tr className="border-b border-gray-100">
              <td className="py-1.5 text-gray-600">Avg Gauge</td>
              {data.carriers.map(c => (
                <td key={c.carrier} className="py-1.5 text-right font-mono text-gray-800">
                  {c.avg_gauge != null ? Math.round(c.avg_gauge) : '\u2014'}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>

      {/* Feeder overlap */}
      {data.feeder_overlap != null && (
        <div className="flex items-center gap-2 text-sm text-gray-600">
          <span>Feeder Overlap: <strong>{(data.feeder_overlap * 100).toFixed(0)}%</strong></span>
          {data.feeder_overlap_badge && (
            <span className={`px-2 py-0.5 text-xs font-medium rounded ${
              data.feeder_overlap_badge === 'Competitive Intensity'
                ? 'bg-red-100 text-red-700'
                : 'bg-teal-100 text-teal-700'
            }`}>
              {data.feeder_overlap_badge}
            </span>
          )}
          {data.feeder_overlap > 0.6 && (
            <span className="text-xs text-gray-500">(fishing in the same pond)</span>
          )}
        </div>
      )}

      {/* Per-carrier detail */}
      {data.carriers.map(c => {
        // Derive strategy from top intl region's z-score + local demand ratio
        const topIntl = (c.international_allocation || []).sort((a, b) => (b.weekly_seats || 0) - (a.weekly_seats || 0))[0]
        const strategy = topIntl ? getHubStrategy(topIntl.connectivity_dependency_index, topIntl.local_demand_ratio) : null
        return (
        <div key={c.carrier} className="border border-gray-200 rounded-lg p-4">
          <div className="flex items-center gap-2 mb-2">
            <h4 className="font-semibold text-gray-800">{c.carrier_name || c.carrier}</h4>
            <StrategyBadge strategy={strategy} />
            {c.demand_alignment && <DemandAlignmentBadge alignment={c.demand_alignment} multiplier={c.market_multiplier} />}
            <CombinedHubBadge
              captureRate={c.feeder_capture_rate}
              avgCircuity={(() => {
                const rows = (c.domestic_connectivity || []).filter(d => d.avg_circuity != null && d.quarterly_pax > 0)
                const totalPax = rows.reduce((s, d) => s + d.quarterly_pax, 0)
                return totalPax > 0
                  ? rows.reduce((s, d) => s + d.avg_circuity * d.quarterly_pax, 0) / totalPax
                  : null
              })()}
            />
          </div>
          {c.feeder_capture_rate != null && (
            <div className="mb-3">
              <InteractiveFeederCapture carrier={c.carrier} hub={data.hub} />
            </div>
          )}

          {c.domestic_connectivity?.length > 0 && (
            <div className="mb-3">
              <h5 className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-1">Domestic</h5>
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-gray-200 text-gray-500 text-xs">
                    <th className="text-left py-1 font-medium">Type</th>
                    <th className="text-right py-1 font-medium">Qtr Pax</th>
                    <th className="text-left py-1 font-medium pl-3">Feeder</th>
                    <th className="text-center py-1 font-medium">Fleet Mix</th>
                    <th className="text-right py-1 font-medium">Flow Efficiency</th>
                  </tr>
                </thead>
                <tbody>
                  {c.domestic_connectivity.map((d, i) => {
                    const fe = flowEfficiency(d.avg_circuity)
                    const narrative = fleetNarrative(d)
                    return (
                    <tr key={i} className="border-b border-gray-100">
                      <td className="py-1 text-gray-800 text-xs">
                        {d.conn_type}
                        {narrative && <div className="text-[10px] italic text-gray-400 mt-0.5">{narrative}</div>}
                      </td>
                      <td className="py-1 text-right font-mono text-gray-800 text-xs">{fmtPax(d.quarterly_pax)}</td>
                      <td className="py-1 pl-3 text-gray-600 text-xs">{d.top_feeder_region || '\u2014'}</td>
                      <td className="py-1 text-center"><FleetMixBar d={d} /></td>
                      <td className={`py-1 text-right text-xs font-medium ${fe.color}`}>{fe.label}</td>
                    </tr>
                  )})}
                </tbody>
              </table>
            </div>
          )}

          {c.international_allocation?.length > 0 && (
            <div>
              <h5 className="text-xs font-semibold text-gray-500 uppercase tracking-wide mb-1">International</h5>
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b border-gray-200 text-gray-500 text-xs">
                    <th className="text-left py-1 font-medium">Region</th>
                    <th className="text-right py-1 font-medium">Wkly Seats</th>
                    <th className="text-right py-1 font-medium">Gauge</th>
                    <th className="text-right py-1 font-medium">CDI</th>
                    <th className="text-right py-1 font-medium">LF</th>
                    <th className="text-right py-1 font-medium">Fleet Age</th>
                    <th className="text-right py-1 font-medium">YoY</th>
                  </tr>
                </thead>
                <tbody>
                  {c.international_allocation.map((r, i) => (
                    <tr key={i} className="border-b border-gray-100">
                      <td className="py-1 text-gray-800 text-xs">{r.region}</td>
                      <td className="py-1 text-right font-mono text-gray-800 text-xs">{fmtNum(r.weekly_seats)}</td>
                      <td className="py-1 text-right font-mono text-gray-600 text-xs">{r.avg_gauge != null ? Math.round(r.avg_gauge) : '\u2014'}</td>
                      <td className="py-1 text-right text-xs">
                        <SignificanceMeter cdi={r.connectivity_dependency_index} label={r.significance_label} />
                      </td>
                      <td className="py-1 text-right font-mono text-gray-600 text-xs">{fmtPct(r.load_factor)}</td>
                      <td className={`py-1 text-right font-mono text-xs ${
                        r.fleet_age == null ? 'text-gray-400' :
                        r.fleet_age <= 8 ? 'text-green-600' :
                        r.fleet_age <= 15 ? 'text-gray-700' : 'text-amber-600'
                      }`}>
                        {r.fleet_age != null ? `${r.fleet_age.toFixed(1)}yr` : '\u2014'}
                      </td>
                      <td className={`py-1 text-right font-mono text-xs ${
                        r.seats_yoy_pct == null ? 'text-gray-400' :
                        r.seats_yoy_pct > 0 ? 'text-green-600' : 'text-red-500'
                      }`}>
                        {fmtYoY(r.seats_yoy_pct)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )})}
    </div>
  )
}

/* ── System Overview Table ── */

function cellColor(metric, value) {
  if (value == null) return ''
  switch (metric) {
    case 'circuity':
      if (value <= 1.10) return 'bg-green-50 text-green-800'
      if (value <= 1.20) return 'bg-gray-50 text-gray-800'
      return 'bg-amber-50 text-amber-800'
    case 'connecting_rate':
      if (value >= 0.40) return 'bg-indigo-100 text-indigo-800'
      if (value >= 0.20) return 'bg-indigo-50 text-indigo-700'
      return 'bg-gray-50 text-gray-600'
    case 'hhi':
      if (value > 0.30) return 'bg-red-50 text-red-700'
      if (value > 0.15) return 'bg-amber-50 text-amber-700'
      return 'bg-green-50 text-green-700'
    case 'intl_depth':
      if (value >= 0.20) return 'bg-blue-50 text-blue-800'
      if (value >= 0.10) return 'bg-blue-50/50 text-blue-700'
      return 'bg-gray-50 text-gray-600'
    case 'feeder_capture':
      if (value >= 0.05) return 'bg-purple-50 text-purple-800'
      return 'bg-gray-50 text-gray-600'
    case 'fleet_age':
      if (value <= 8) return 'bg-green-50 text-green-700'
      if (value <= 15) return 'bg-gray-50 text-gray-700'
      return 'bg-amber-50 text-amber-700'
    default:
      return ''
  }
}

/* ── HHI Explainer ── */

function HHIExplainer({ airline, onClose }) {
  // Use total_seats (carrier's own seats at each hub) for internal share computation
  // seat_share is CBSA market share (e.g., DL@ATL = 77% of ATL metro) — wrong for HHI
  const rawHubs = (airline.hubs || []).filter(h => (h.total_seats || 0) > 0)
  const totalSeatsAll = rawHubs.reduce((sum, h) => sum + (h.total_seats || 0), 0)
  const hubs = rawHubs
    .map(h => ({ ...h, internal_share: totalSeatsAll > 0 ? (h.total_seats || 0) / totalSeatsAll : 0 }))
    .sort((a, b) => b.internal_share - a.internal_share)

  // HHI = sum of (share_i)^2.  If one hub has 100% → HHI = 1.0 (max concentration)
  // If N hubs equally split → HHI = 1/N (min for that count)
  const hhi = hubs.reduce((sum, h) => sum + h.internal_share ** 2, 0)
  const equalHHI = hubs.length > 0 ? 1 / hubs.length : 0

  // Color each hub bar segment
  const hubColors = [
    'bg-indigo-500', 'bg-sky-500', 'bg-emerald-500', 'bg-amber-500',
    'bg-rose-500', 'bg-violet-500', 'bg-teal-500', 'bg-orange-500',
    'bg-pink-500', 'bg-cyan-500', 'bg-lime-500', 'bg-fuchsia-500',
    'bg-blue-500', 'bg-green-500', 'bg-yellow-500', 'bg-red-500',
    'bg-purple-500', 'bg-slate-500', 'bg-zinc-500', 'bg-stone-500',
  ]
  const sqColors = [
    'bg-indigo-300', 'bg-sky-300', 'bg-emerald-300', 'bg-amber-300',
    'bg-rose-300', 'bg-violet-300', 'bg-teal-300', 'bg-orange-300',
    'bg-pink-300', 'bg-cyan-300', 'bg-lime-300', 'bg-fuchsia-300',
    'bg-blue-300', 'bg-green-300', 'bg-yellow-300', 'bg-red-300',
    'bg-purple-300', 'bg-slate-300', 'bg-zinc-300', 'bg-stone-300',
  ]

  const [hoveredHub, setHoveredHub] = useState(null)

  return (
    <div className="border border-gray-200 rounded-lg bg-white shadow-lg p-4 space-y-4 max-w-md">
      <div className="flex items-center justify-between">
        <h4 className="text-sm font-bold text-gray-900">
          Hub Concentration: {airline.carrier_name || airline.carrier}
        </h4>
        <button onClick={onClose} className="text-gray-400 hover:text-gray-600 text-lg leading-none">&times;</button>
      </div>

      {/* Concept */}
      <p className="text-xs text-gray-500">
        HHI (Herfindahl-Hirschman Index) measures how concentrated an airline's seats are across its hubs.
        Each hub's seat share is <strong>squared</strong>, then summed. A single-hub airline scores 1.0;
        perfectly equal distribution across N hubs scores 1/N.
      </p>

      {/* Step 1: Seat share bar */}
      <div>
        <div className="text-[10px] font-semibold text-gray-500 uppercase tracking-wide mb-1">
          Step 1: Internal Seat Share by Hub
        </div>
        <div className="flex h-6 rounded overflow-hidden">
          {hubs.map((h, i) => (
            <div
              key={h.airport}
              className={`${hubColors[i % hubColors.length]} relative transition-opacity ${
                hoveredHub != null && hoveredHub !== i ? 'opacity-30' : ''
              }`}
              style={{ width: `${h.internal_share * 100}%` }}
              onMouseEnter={() => setHoveredHub(i)}
              onMouseLeave={() => setHoveredHub(null)}
            >
              {h.internal_share > 0.08 && (
                <span className="absolute inset-0 flex items-center justify-center text-[10px] font-bold text-white">
                  {h.airport}
                </span>
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Step 2: Squared contribution */}
      <div>
        <div className="text-[10px] font-semibold text-gray-500 uppercase tracking-wide mb-1">
          Step 2: Square Each Share (HHI contribution)
        </div>
        <div className="space-y-1">
          {hubs.map((h, i) => {
            const share = h.internal_share
            const sq = share ** 2
            // Scale bar: max possible squared share is 1.0
            const barPct = Math.min(100, sq * 100 / Math.max(hhi, 0.01) * 100)
            const isHovered = hoveredHub === i
            return (
              <div
                key={h.airport}
                className={`flex items-center gap-2 text-xs transition-opacity ${
                  hoveredHub != null && !isHovered ? 'opacity-40' : ''
                }`}
                onMouseEnter={() => setHoveredHub(i)}
                onMouseLeave={() => setHoveredHub(null)}
              >
                <span className="w-8 text-right font-mono font-medium text-gray-700">{h.airport}</span>
                <span className="w-14 text-right font-mono text-gray-500">
                  {(share * 100).toFixed(1)}%
                </span>
                <span className="text-gray-400 text-[10px]">&sup2;</span>
                <div className="flex-1 h-3 bg-gray-100 rounded overflow-hidden">
                  <div
                    className={`h-full rounded ${sqColors[i % sqColors.length]} transition-all ${isHovered ? 'ring-1 ring-gray-400' : ''}`}
                    style={{ width: `${(sq / Math.max(hhi, 0.001)) * 100}%` }}
                  />
                </div>
                <span className="w-14 text-right font-mono text-gray-600">
                  {(sq * 1000).toFixed(1)}
                  <span className="text-gray-400 text-[10px]">/1k</span>
                </span>
              </div>
            )
          })}
        </div>
      </div>

      {/* Result */}
      <div className="flex items-center gap-3 pt-2 border-t border-gray-100">
        <div>
          <div className="text-[10px] font-semibold text-gray-500 uppercase tracking-wide">HHI</div>
          <div className={`text-lg font-bold ${
            hhi > 0.30 ? 'text-red-600' : hhi > 0.15 ? 'text-amber-600' : 'text-green-600'
          }`}>
            {hhi.toFixed(3)}
          </div>
        </div>
        <div className="text-xs text-gray-500 space-y-0.5">
          <div>
            {hhi > 0.30
              ? 'Highly concentrated \u2014 one hub dominates the network'
              : hhi > 0.15
              ? 'Moderately concentrated \u2014 a few large hubs'
              : 'Distributed \u2014 seats spread across many hubs'}
          </div>
          <div className="text-gray-400">
            Equal split ({hubs.length} hubs) would be {equalHHI.toFixed(3)}
          </div>
        </div>
      </div>
    </div>
  )
}

/* ── Circuity Explainer ── */

function CircuityExplainer({ airline, onClose }) {
  const hubs = (airline.hubs || []).filter(h => h.avg_circuity != null)
    .sort((a, b) => (b.connecting_pax || 0) - (a.connecting_pax || 0))

  const totalPax = hubs.reduce((sum, h) => sum + (h.connecting_pax || 0), 0)
  const systemCircuity = totalPax > 0
    ? hubs.reduce((sum, h) => sum + (h.avg_circuity || 0) * (h.connecting_pax || 0), 0) / totalPax
    : null

  const circuityColor = v => {
    if (v <= 1.15) return 'bg-green-500'
    if (v <= 1.30) return 'bg-amber-500'
    return 'bg-red-500'
  }

  return (
    <div className="border border-gray-200 rounded-lg bg-white shadow-lg p-4 space-y-4 max-w-md">
      <div className="flex items-center justify-between">
        <h4 className="text-sm font-bold text-gray-900">
          System Circuity: {airline.carrier_name || airline.carrier}
        </h4>
        <button onClick={onClose} className="text-gray-400 hover:text-gray-600 text-lg leading-none">&times;</button>
      </div>

      <p className="text-xs text-gray-500">
        Circuity measures how much further connecting passengers travel vs. a direct flight.
        1.0× = perfectly direct; higher = more detour. System value is pax-weighted across hubs.
      </p>

      <div className="space-y-1.5">
        {hubs.map(h => {
          const paxWeight = totalPax > 0 ? (h.connecting_pax || 0) / totalPax : 0
          return (
            <div key={h.airport} className="flex items-center gap-2 text-xs">
              <span className="w-8 text-right font-mono font-medium text-gray-700">{h.airport}</span>
              <div className="flex-1 h-3 bg-gray-100 rounded overflow-hidden">
                <div
                  className={`h-full rounded ${circuityColor(h.avg_circuity)}`}
                  style={{ width: `${Math.min(100, ((h.avg_circuity - 1) / 0.5) * 100)}%`, opacity: 0.4 + paxWeight * 1.5 }}
                />
              </div>
              <span className="w-12 text-right font-mono text-gray-600">{h.avg_circuity.toFixed(2)}×</span>
              <span className="w-12 text-right font-mono text-gray-400">{fmtPax(h.connecting_pax)}</span>
            </div>
          )
        })}
      </div>

      {systemCircuity != null && (
        <div className="flex items-center gap-3 pt-2 border-t border-gray-100">
          <div>
            <div className="text-[10px] font-semibold text-gray-500 uppercase tracking-wide">System</div>
            <div className={`text-lg font-bold ${
              systemCircuity <= 1.15 ? 'text-green-600' : systemCircuity <= 1.30 ? 'text-amber-600' : 'text-red-600'
            }`}>
              {systemCircuity.toFixed(3)}×
            </div>
          </div>
          <div className="text-xs text-gray-500">
            = Σ(hub circuity × hub pax) / Σ(hub pax)
          </div>
        </div>
      )}
    </div>
  )
}

/* ── Connecting Rate Explainer ── */

function ConnectingRateExplainer({ airline, onClose }) {
  // connecting_pax is DB1C 100% census ÷10 for MCQ compat; ×10 restores actual count
  // nonstop_pax is T100 total origin enplanements (all pax, not just nonstop)
  // system_connecting_rate = Σ(connecting_pax×10) / Σ(nonstop_pax)
  const hubs = (airline.hubs || []).filter(h =>
    (h.connecting_pax != null || h.nonstop_pax != null)
  ).sort((a, b) => (b.nonstop_pax || 0) - (a.nonstop_pax || 0))

  const totalConnScaled = hubs.reduce((sum, h) => sum + (h.connecting_pax || 0) * 10, 0)
  const totalT100Pax = hubs.reduce((sum, h) => sum + (h.nonstop_pax || 0), 0)
  const systemRate = totalT100Pax > 0 ? totalConnScaled / totalT100Pax : null

  // Find max hub rate for bar scaling
  const hubRates = hubs.map(h => {
    const conn = (h.connecting_pax || 0) * 10
    const t100 = h.nonstop_pax || 0
    return { ...h, connScaled: conn, t100Pax: t100, rate: t100 > 0 ? conn / t100 : 0 }
  })
  const maxRate = Math.max(...hubRates.map(h => h.rate), 0.01)

  return (
    <div className="border border-gray-200 rounded-lg bg-white shadow-lg p-4 space-y-4 max-w-lg">
      <div className="flex items-center justify-between">
        <h4 className="text-sm font-bold text-gray-900">
          Connecting Rate: {airline.carrier_name || airline.carrier}
        </h4>
        <button onClick={onClose} className="text-gray-400 hover:text-gray-600 text-lg leading-none">&times;</button>
      </div>

      <p className="text-xs text-gray-500">
        Connecting rate = DB1C connecting pax (×10) / T100 total origin enplanements.
        Shows which hubs generate the most connecting traffic relative to their total passenger base.
      </p>

      <div className="space-y-1.5">
        {hubRates.map(h => (
          <div key={h.airport} className="flex items-center gap-2 text-xs">
            <span className="w-8 text-right font-mono font-medium text-gray-700">{h.airport}</span>
            <div className="flex-1 h-4 bg-gray-100 rounded overflow-hidden">
              <div className="h-full bg-indigo-500 rounded"
                style={{ width: `${(h.rate / maxRate) * 100}%` }}
                title={`${fmtPax(h.connScaled)} connecting / ${fmtPax(h.t100Pax)} T100 pax`}
              />
            </div>
            <span className="w-16 text-right font-mono text-gray-600">
              {h.t100Pax > 0 ? (h.rate * 100).toFixed(1) + '%' : '\u2014'}
            </span>
          </div>
        ))}
      </div>

      <div className="flex items-center gap-2 text-[10px] text-gray-400">
        <div className="w-3 h-2 bg-indigo-500 rounded" /> Connecting rate per hub (bar scaled to max)
      </div>

      {systemRate != null && (
        <div className="flex items-center gap-3 pt-2 border-t border-gray-100">
          <div>
            <div className="text-[10px] font-semibold text-gray-500 uppercase tracking-wide">System Rate</div>
            <div className={`text-lg font-bold ${
              systemRate >= 0.40 ? 'text-indigo-700' : systemRate >= 0.20 ? 'text-indigo-500' : 'text-gray-600'
            }`}>
              {(systemRate * 100).toFixed(1)}%
            </div>
          </div>
          <div className="text-xs text-gray-500">
            = {fmtPax(totalConnScaled)} conn / {fmtPax(totalT100Pax)} T100 pax
          </div>
        </div>
      )}
    </div>
  )
}

/* ── Intl Depth Explainer ── */

function IntlDepthExplainer({ airline, onClose }) {
  const hubs = (airline.hubs || []).sort((a, b) => (b.total_seats || 0) - (a.total_seats || 0))

  const totalIntlWeekly = hubs.reduce((sum, h) => sum + (h.intl_weekly_seats || 0), 0)
  const totalSeats = hubs.reduce((sum, h) => sum + (h.total_seats || 0), 0)
  const weeklyDomSeats = totalSeats / 13 // approximate weekly from quarterly
  const intlDepth = weeklyDomSeats > 0 ? totalIntlWeekly / weeklyDomSeats : null
  const maxIntl = Math.max(...hubs.map(h => h.intl_weekly_seats || 0), 1)

  return (
    <div className="border border-gray-200 rounded-lg bg-white shadow-lg p-4 space-y-4 max-w-md">
      <div className="flex items-center justify-between">
        <h4 className="text-sm font-bold text-gray-900">
          International Depth: {airline.carrier_name || airline.carrier}
        </h4>
        <button onClick={onClose} className="text-gray-400 hover:text-gray-600 text-lg leading-none">&times;</button>
      </div>

      <p className="text-xs text-gray-500">
        Intl depth = total intl weekly seats / total weekly seats. Shows how much of the
        network's capacity is devoted to international service. Per-hub breakdown below.
      </p>

      <div className="space-y-1.5">
        {hubs.map(h => {
          const intlSeats = h.intl_weekly_seats || 0
          return (
            <div key={h.airport} className="flex items-center gap-2 text-xs">
              <span className="w-8 text-right font-mono font-medium text-gray-700">{h.airport}</span>
              <div className="flex-1 h-3 bg-gray-100 rounded overflow-hidden">
                <div
                  className={`h-full rounded ${intlSeats > 0 ? 'bg-blue-500' : 'bg-gray-200'}`}
                  style={{ width: `${(intlSeats / maxIntl) * 100}%` }}
                />
              </div>
              <span className="w-16 text-right font-mono text-gray-600">
                {intlSeats > 0 ? fmtNum(intlSeats) : '\u2014'}
              </span>
            </div>
          )
        })}
      </div>

      {intlDepth != null && (
        <div className="flex items-center gap-3 pt-2 border-t border-gray-100">
          <div>
            <div className="text-[10px] font-semibold text-gray-500 uppercase tracking-wide">Intl Depth</div>
            <div className={`text-lg font-bold ${
              intlDepth >= 0.20 ? 'text-blue-700' : intlDepth >= 0.10 ? 'text-blue-500' : 'text-gray-600'
            }`}>
              {(intlDepth * 100).toFixed(1)}%
            </div>
          </div>
          <div className="text-xs text-gray-500">
            = {fmtNum(totalIntlWeekly)} intl wkly / {fmtNum(Math.round(weeklyDomSeats))} total wkly
          </div>
        </div>
      )}
    </div>
  )
}

/* ── Feeder Capture Explainer ── */

function FeederCaptureExplainer({ airline, onClose }) {
  const hubs = (airline.hubs || []).filter(h => h.feeder_capture_rate != null)
    .sort((a, b) => (b.feeder_capture_rate || 0) - (a.feeder_capture_rate || 0))

  const maxRate = Math.max(...hubs.map(h => h.feeder_capture_rate || 0), 0.01)

  return (
    <div className="border border-gray-200 rounded-lg bg-white shadow-lg p-4 space-y-4 max-w-md">
      <div className="flex items-center justify-between">
        <h4 className="text-sm font-bold text-gray-900">
          Feeder Capture: {airline.carrier_name || airline.carrier}
        </h4>
        <button onClick={onClose} className="text-gray-400 hover:text-gray-600 text-lg leading-none">&times;</button>
      </div>

      <p className="text-xs text-gray-500">
        Feeder capture rate = share of connecting passengers from "captive" origins where the
        carrier has ≥60% of departures. High capture = fortress-like control of feed.
        Drill into any hub to adjust the captive threshold.
      </p>

      <div className="space-y-1.5">
        {hubs.map(h => (
          <div key={h.airport} className="flex items-center gap-2 text-xs">
            <span className="w-8 text-right font-mono font-medium text-gray-700">{h.airport}</span>
            <div className="flex-1 h-3 bg-gray-100 rounded overflow-hidden">
              <div
                className="h-full rounded bg-purple-500"
                style={{ width: `${((h.feeder_capture_rate || 0) / maxRate) * 100}%` }}
              />
            </div>
            <span className="w-14 text-right font-mono text-gray-600">
              {(h.feeder_capture_rate * 100).toFixed(1)}%
            </span>
          </div>
        ))}
      </div>

      {hubs.length > 0 && (
        <div className="pt-2 border-t border-gray-100 text-xs text-gray-500">
          System feeder capture = {airline.system_feeder_capture != null
            ? (airline.system_feeder_capture * 100).toFixed(1) + '%'
            : '\u2014'
          } (pax-weighted across hubs)
        </div>
      )}
    </div>
  )
}

/* ── Fleet Age Explainer ── */

function FleetAgeExplainer({ airline, onClose }) {
  const hubs = (airline.hubs || []).filter(h => h.fleet_age != null)
    .sort((a, b) => (b.total_departures || 0) - (a.total_departures || 0))

  const systemAge = airline.system_fleet_age

  const ageColor = v => {
    if (v <= 8) return 'text-green-600'
    if (v <= 15) return 'text-gray-700'
    return 'text-amber-600'
  }

  const ageBg = v => {
    if (v <= 8) return 'bg-green-500'
    if (v <= 15) return 'bg-gray-400'
    return 'bg-amber-500'
  }

  const ageLabel = v => {
    if (v <= 5) return 'Very New'
    if (v <= 10) return 'Modern'
    if (v <= 18) return 'Mature'
    return 'Aging'
  }

  // Compute max age for bar scaling
  const allAges = hubs.map(h => h.fleet_age).filter(Boolean)
  const maxAge = allAges.length > 0 ? Math.max(...allAges, 25) : 25

  return (
    <div className="border border-gray-200 rounded-lg bg-white shadow-lg p-4 space-y-4 max-w-lg">
      <div className="flex items-center justify-between">
        <h4 className="text-sm font-bold text-gray-900">
          Fleet Age: {airline.carrier_name || airline.carrier}
        </h4>
        <button onClick={onClose} className="text-gray-400 hover:text-gray-600 text-lg leading-none">&times;</button>
      </div>

      <p className="text-xs text-gray-500">
        Departure-weighted average aircraft age per hub. Computed from T100 aircraft type codes
        mapped to introduction years. Lower = newer fleet, typically lower maintenance and better fuel efficiency.
      </p>

      {systemAge != null && (
        <div className="flex items-center gap-3 pt-2 border-t border-gray-100">
          <div>
            <div className="text-[10px] font-semibold text-gray-500 uppercase tracking-wide">System Average</div>
            <div className={`text-lg font-bold ${ageColor(systemAge)}`}>
              {systemAge.toFixed(1)} yr
            </div>
          </div>
          <div className="text-xs text-gray-500">
            {ageLabel(systemAge)} fleet
          </div>
        </div>
      )}

      {hubs.length > 0 && (
        <div className="pt-2 border-t border-gray-100 space-y-1.5">
          <div className="text-[10px] font-semibold text-gray-500 uppercase tracking-wide">Per-Hub Breakdown</div>
          {hubs.map(h => (
            <div key={h.airport} className="flex items-center gap-2">
              <span className="text-xs font-mono font-semibold w-8 text-gray-700">{h.airport}</span>
              <div className="flex-1 h-4 bg-gray-100 rounded overflow-hidden relative">
                <div
                  className={`h-full rounded ${ageBg(h.fleet_age)}`}
                  style={{ width: `${(h.fleet_age / maxAge) * 100}%`, opacity: 0.7 }}
                />
              </div>
              <span className={`text-xs font-semibold w-12 text-right ${ageColor(h.fleet_age)}`}>
                {h.fleet_age.toFixed(1)}yr
              </span>
            </div>
          ))}
        </div>
      )}

      <div className="pt-2 border-t border-gray-100 space-y-1 text-[10px] text-gray-500">
        <div className="flex gap-3">
          <span><span className="inline-block w-2 h-2 rounded bg-green-500 mr-1" />&le;8 yr: Modern fleet</span>
          <span><span className="inline-block w-2 h-2 rounded bg-gray-400 mr-1" />8-15 yr: Mature</span>
          <span><span className="inline-block w-2 h-2 rounded bg-amber-500 mr-1" />&gt;15 yr: Aging</span>
        </div>
      </div>
    </div>
  )
}

/* ── Portfolio Explainer ── */

function PortfolioExplainer({ airline, onClose }) {
  const hubs = (airline.hubs || []).filter(h => h.demand_alignment != null)
    .sort((a, b) => (b.total_seats || 0) - (a.total_seats || 0))

  const bucketStyles = {
    'Network Funnel': 'bg-red-100 text-red-700 border-red-300',
    'O&D Anchor': 'bg-emerald-100 text-emerald-700 border-emerald-300',
    'Balanced': 'bg-gray-100 text-gray-600 border-gray-300',
  }

  const bucketExplain = {
    'Network Funnel': '>1.5M seats per million metro residents — more capacity than local demand supports',
    'O&D Anchor': '<500K seats per million metro residents — capacity matches local O&D demand',
    'Balanced': '500K–1.5M seats per million — mix of connecting and local demand',
  }

  return (
    <div className="border border-gray-200 rounded-lg bg-white shadow-lg p-4 space-y-4 max-w-md">
      <div className="flex items-center justify-between">
        <h4 className="text-sm font-bold text-gray-900">
          Hub Portfolio: {airline.carrier_name || airline.carrier}
        </h4>
        <button onClick={onClose} className="text-gray-400 hover:text-gray-600 text-lg leading-none">&times;</button>
      </div>

      <p className="text-xs text-gray-500">
        Each hub is classified by its market multiplier (seats per million metro residents).
        The portfolio mix reveals whether the network is funnel-dependent or locally anchored.
      </p>

      <div className="space-y-2">
        {hubs.map(h => (
          <div key={h.airport} className="flex items-center gap-2 text-xs">
            <span className="w-8 text-right font-mono font-medium text-gray-700">{h.airport}</span>
            <span className={`inline-flex items-center px-2 py-0.5 rounded border text-[10px] font-medium ${
              bucketStyles[h.demand_alignment] || bucketStyles['Balanced']
            }`}>
              {h.demand_alignment}
            </span>
            <span className="font-mono text-gray-500">
              {h.market_multiplier != null ? (h.market_multiplier / 1e6).toFixed(1) + 'M seats/M pop' : '\u2014'}
            </span>
          </div>
        ))}
      </div>

      {/* Thresholds legend */}
      <div className="pt-2 border-t border-gray-100 space-y-1">
        {Object.entries(bucketExplain).map(([bucket, explain]) => (
          <div key={bucket} className="flex items-start gap-2 text-[10px]">
            <span className={`inline-flex items-center px-1.5 py-0.5 rounded border shrink-0 font-medium ${bucketStyles[bucket]}`}>
              {bucket}
            </span>
            <span className="text-gray-500">{explain}</span>
          </div>
        ))}
      </div>
    </div>
  )
}


function SystemOverview({ airlines }) {
  if (!airlines?.length) return null

  // explainerState: { metric: string, carrier: string } | null
  const [explainerState, setExplainerState] = useState(null)

  const toggleExplainer = (metricKey, carrier) => {
    setExplainerState(prev =>
      prev && prev.metric === metricKey && prev.carrier === carrier ? null : { metric: metricKey, carrier }
    )
  }

  // Sort by total connecting pax descending
  const sorted = [...airlines].sort((a, b) => (b.total_connecting_pax || 0) - (a.total_connecting_pax || 0))

  const metrics = [
    { key: 'system_circuity', label: 'System Circuity', colorKey: 'circuity',
      fmt: v => v != null ? v.toFixed(2) + '\u00D7' : '\u2014',
      Explainer: CircuityExplainer },
    { key: 'system_connecting_rate', label: 'Connecting Rate', colorKey: 'connecting_rate',
      fmt: v => v != null ? (v * 100).toFixed(1) + '%' : '\u2014',
      Explainer: ConnectingRateExplainer },
    { key: 'system_feeder_capture', label: 'Feeder Capture', colorKey: 'feeder_capture',
      fmt: v => v != null ? (v * 100).toFixed(1) + '%' : '\u2014',
      Explainer: FeederCaptureExplainer },
    { key: 'hub_concentration_hhi', label: 'Hub Concentration (HHI)', colorKey: 'hhi',
      fmt: v => v != null ? v.toFixed(3) : '\u2014',
      Explainer: HHIExplainer },
    { key: 'intl_depth', label: 'Intl Depth', colorKey: 'intl_depth',
      fmt: v => v != null ? (v * 100).toFixed(1) + '%' : '\u2014',
      Explainer: IntlDepthExplainer },
    { key: 'system_fleet_age', label: 'Fleet Age', colorKey: 'fleet_age',
      fmt: v => v != null ? v.toFixed(1) + ' yr' : '\u2014',
      Explainer: FleetAgeExplainer },
    { key: 'hub_count', label: 'Hub Count', colorKey: null,
      fmt: v => v != null ? v : '\u2014' },
    { key: 'demand_alignment_mix', label: 'Hub Portfolio', colorKey: null,
      fmt: v => {
        if (!v) return '\u2014'
        const parts = []
        if (v.funnel) parts.push(`${v.funnel}F`)
        if (v.anchor) parts.push(`${v.anchor}A`)
        if (v.balanced) parts.push(`${v.balanced}B`)
        return parts.join('/') || '\u2014'
      },
      Explainer: PortfolioExplainer },
    { key: 'avg_market_multiplier', label: 'Avg Multiplier', colorKey: null,
      fmt: v => v != null ? (v / 1e6).toFixed(1) + 'M' : '\u2014' },
  ]

  return (
    <div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-gray-200 text-gray-500 text-xs">
              <th className="text-left py-2 font-medium sticky left-0 bg-white z-10">Metric</th>
              {sorted.map(a => (
                <th key={a.carrier} className="text-center py-2 font-medium min-w-[80px]">
                  <div className="font-bold text-gray-800">{a.carrier}</div>
                  <div className="text-[10px] text-gray-400 font-normal">{a.carrier_name}</div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {metrics.map(m => (
              <tr key={m.key} className="border-b border-gray-100">
                <td className="py-2 text-gray-700 font-medium text-xs sticky left-0 bg-white z-10 pr-4">
                  {m.label}
                  {m.Explainer && (
                    <span className="ml-1 text-[10px] text-indigo-500 font-normal">(click cell)</span>
                  )}
                </td>
                {sorted.map(a => {
                  const val = a[m.key]
                  const colorClass = m.colorKey ? cellColor(m.colorKey, val) : ''
                  const hasExplainer = !!m.Explainer
                  const isActive = explainerState?.metric === m.key && explainerState?.carrier === a.carrier
                  return (
                    <td
                      key={a.carrier}
                      className={`py-2 text-center font-mono text-xs ${colorClass} ${
                        hasExplainer ? 'cursor-pointer hover:ring-1 hover:ring-indigo-300 rounded' : ''
                      } ${isActive ? 'ring-2 ring-indigo-500' : ''}`}
                      onClick={hasExplainer ? () => toggleExplainer(m.key, a.carrier) : undefined}
                    >
                      {m.fmt(val)}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Explainer panel */}
      {explainerState && (() => {
        const airline = sorted.find(a => a.carrier === explainerState.carrier)
        const metricDef = metrics.find(m => m.key === explainerState.metric)
        if (!airline || !metricDef?.Explainer) return null
        const ExplainerComponent = metricDef.Explainer
        return (
          <div className="mt-3">
            <ExplainerComponent airline={airline} onClose={() => setExplainerState(null)} />
          </div>
        )
      })()}

      {/* Legend */}
      <div className="mt-3 flex flex-wrap gap-4 text-[10px] text-gray-500">
        <span>Circuity: <span className="text-green-700">green</span> ≤1.10, <span className="text-amber-700">amber</span> &gt;1.20</span>
        <span>HHI: <span className="text-red-700">red</span> &gt;0.30 (concentrated), <span className="text-green-700">green</span> &lt;0.15</span>
        <span>Fleet Age: <span className="text-green-700">green</span> &le;8yr, <span className="text-amber-700">amber</span> &gt;15yr</span>
        <span>Portfolio: F=Funnel, A=Anchor, B=Balanced</span>
      </div>
    </div>
  )
}

/* ── Main Panel ── */

export default function HubIntensityPanel() {
  const [mode, setMode] = useState('single') // 'single', 'compare', or 'system'
  const [selectedCarrier, setSelectedCarrier] = useState('DL')
  const [compareInput, setCompareInput] = useState('DL@ATL, UA@ORD')

  const { data: leaderboard } = useHubLeaderboard()
  const { data: intensityData, isLoading: loadingSingle } = useHubIntensity(
    mode === 'single' ? selectedCarrier : null
  )

  // Parse compare pairs: "DL@ATL, UA@ORD" → [{carrier:'DL', hub:'ATL'}, ...]
  const comparePairs = useMemo(() => {
    if (mode !== 'compare') return []
    return compareInput.split(',').map(s => s.trim()).filter(Boolean).map(s => {
      const [carrier, hub] = s.split('@').map(p => p.trim().toUpperCase())
      return carrier && hub ? { carrier, hub } : null
    }).filter(Boolean)
  }, [mode, compareInput])

  // Unique carriers needed for compare
  const compareCarrierSet = useMemo(() => [...new Set(comparePairs.map(p => p.carrier))], [comparePairs])

  // Fetch intensity for each unique carrier in compare mode
  const { data: compareCarrier1 } = useHubIntensity(mode === 'compare' && compareCarrierSet[0] ? compareCarrierSet[0] : null)
  const { data: compareCarrier2 } = useHubIntensity(mode === 'compare' && compareCarrierSet[1] ? compareCarrierSet[1] : null)
  const { data: compareCarrier3 } = useHubIntensity(mode === 'compare' && compareCarrierSet[2] ? compareCarrierSet[2] : null)

  const loadingCompare = mode === 'compare' && comparePairs.length > 0 && !compareCarrier1

  // Build resolved compare hubs
  const compareHubs = useMemo(() => {
    if (mode !== 'compare') return []
    const carrierDataMap = {}
    if (compareCarrier1) carrierDataMap[compareCarrier1.carrier] = compareCarrier1
    if (compareCarrier2) carrierDataMap[compareCarrier2.carrier] = compareCarrier2
    if (compareCarrier3) carrierDataMap[compareCarrier3.carrier] = compareCarrier3
    return comparePairs.map(({ carrier, hub }) => {
      const cData = carrierDataMap[carrier]
      if (!cData?.hubs) return null
      const hubData = cData.hubs.find(h => h.hub === hub)
      if (!hubData) return null
      return { ...hubData, _carrier: carrier, _carrierName: cData.carrier_name || carrier }
    }).filter(Boolean)
  }, [mode, comparePairs, compareCarrier1, compareCarrier2, compareCarrier3])

  // Available carriers from leaderboard
  const carriers = useMemo(() => {
    if (!leaderboard?.airlines) return []
    return leaderboard.airlines.map(a => ({
      code: a.carrier,
      name: a.carrier_name || a.carrier,
    }))
  }, [leaderboard])

  return (
    <div className="space-y-4">
      {/* Mode toggle + controls */}
      <div className="flex flex-wrap items-center gap-3">
        <div className="flex rounded-lg border border-gray-200 overflow-hidden">
          <button
            className={`px-3 py-1.5 text-sm font-medium transition-colors ${
              mode === 'single' ? 'bg-indigo-600 text-white' : 'bg-white text-gray-600 hover:bg-gray-50'
            }`}
            onClick={() => setMode('single')}
          >
            Single Airline
          </button>
          <button
            className={`px-3 py-1.5 text-sm font-medium transition-colors ${
              mode === 'compare' ? 'bg-indigo-600 text-white' : 'bg-white text-gray-600 hover:bg-gray-50'
            }`}
            onClick={() => setMode('compare')}
          >
            Compare Hubs
          </button>
          <button
            className={`px-3 py-1.5 text-sm font-medium transition-colors ${
              mode === 'system' ? 'bg-indigo-600 text-white' : 'bg-white text-gray-600 hover:bg-gray-50'
            }`}
            onClick={() => setMode('system')}
          >
            System Overview
          </button>
        </div>

        {mode === 'single' && (
          <select
            value={selectedCarrier}
            onChange={e => setSelectedCarrier(e.target.value)}
            className="border border-gray-300 rounded-md px-2 py-1.5 text-sm"
          >
            {carriers.map(c => (
              <option key={c.code} value={c.code}>{c.name} ({c.code})</option>
            ))}
          </select>
        )}

        {mode === 'compare' && (
          <div className="flex items-center gap-2">
            <input
              type="text"
              placeholder="DL@ATL, UA@ORD"
              value={compareInput}
              onChange={e => setCompareInput(e.target.value.toUpperCase())}
              className="border border-gray-300 rounded-md px-2 py-1.5 text-sm w-64"
            />
            <span className="text-[10px] text-gray-400">carrier@hub, carrier@hub</span>
          </div>
        )}
      </div>

      {/* Period badge */}
      {intensityData?.period && mode === 'single' && (
        <div className="text-xs text-gray-500">
          Showing {intensityData.period.year} Q{intensityData.period.quarter}
          {intensityData.carrier_name && <span> \u2014 {intensityData.carrier_name}</span>}
        </div>
      )}
      {mode === 'system' && leaderboard?.period && (
        <div className="text-xs text-gray-500">
          System comparison \u2014 {leaderboard.period.year} Q{leaderboard.period.quarter}
        </div>
      )}

      {/* Loading */}
      {(loadingSingle || loadingCompare) && (
        <div className="text-sm text-gray-500 py-8 text-center">Loading hub intensity data...</div>
      )}

      {/* Single airline view */}
      {mode === 'single' && intensityData?.hubs && (
        <div className="space-y-3">
          {intensityData.hubs.map(hub => (
            <HubIntensityCard key={hub.hub} hub={hub} carrier={selectedCarrier} />
          ))}
          {intensityData.hubs.length === 0 && (
            <div className="text-sm text-gray-500 py-8 text-center">
              No hub intensity data for {selectedCarrier}
            </div>
          )}
        </div>
      )}

      {/* Compare view — side by side hub cards */}
      {mode === 'compare' && compareHubs.length > 0 && (
        <div className={`grid gap-4 ${compareHubs.length >= 2 ? 'grid-cols-2' : 'grid-cols-1'}`}>
          {compareHubs.map((hub, i) => (
            <div key={`${hub._carrier}-${hub.hub}`}>
              <div className="text-xs font-semibold text-indigo-600 mb-1">{hub._carrierName} ({hub._carrier})</div>
              <HubIntensityCard hub={hub} carrier={hub._carrier} />
            </div>
          ))}
        </div>
      )}

      {/* System overview */}
      {mode === 'system' && leaderboard?.airlines && (
        <SystemOverview airlines={leaderboard.airlines} />
      )}
    </div>
  )
}
