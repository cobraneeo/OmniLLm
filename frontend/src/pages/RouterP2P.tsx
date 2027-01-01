import React, { useCallback, useEffect, useState } from 'react'
import { Copy, Globe, LogOut, UserPlus } from 'lucide-react'
import { api } from '../api'
import { P2PMember, P2PSettings, P2PView } from '../types'

const REFRESH_MS = 3000

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

function memberState(m: P2PMember): { text: string; tone: string } {
  if (!m.online) return { text: 'desconectado', tone: '' }
  if (m.unreachable) return { text: 'no se ha podido conectar', tone: 'err' }
  if (!m.model) return { text: 'sin modelo que compartir', tone: '' }
  return m.active >= m.slots ? { text: 'ocupado', tone: 'warn' } : { text: 'disponible', tone: 'ok' }
}

/** The P2P network: this machine lends its local model to the members and can use theirs. */
export function P2PCard({ onError }: { onError: (msg: string) => void }) {
  const [view, setView] = useState<P2PView | null>(null)
  const [invite, setInvite] = useState('')
  const [name, setName] = useState('')
  const [server, setServer] = useState('')
  const [slots, setSlots] = useState('')
  const [code, setCode] = useState('')
  const [copied, setCopied] = useState(false)
  const [busy, setBusy] = useState(false)

  const load = useCallback(() => {
    // Quiet: the next one comes in a moment.
    if (!document.hidden) api.getP2P().then(setView).catch(() => {})
  }, [])
  useEffect(() => {
    load()
    const timer = setInterval(load, REFRESH_MS)
    return () => clearInterval(timer)
  }, [load])

  const settings = view?.settings
  useEffect(() => {
    if (settings) setSlots(String(settings.share_slots))
  }, [settings?.share_slots])

  const run = async (fn: () => Promise<P2PView>): Promise<boolean> => {
    setBusy(true)
    onError('')
    try {
      setView(await fn())
      return true
    } catch (e) {
      onError(errText(e))
      load()
      return false
    } finally {
      setBusy(false)
    }
  }
  const change = (s: Partial<P2PSettings>) => run(() => api.setP2P(s))

  const join = async () => {
    const ok = await run(() =>
      api.setP2P({ invite: invite.trim(), ...(name.trim() ? { name: name.trim() } : {}), ...(server.trim() ? { server: server.trim() } : {}) }),
    )
    if (ok) setInvite('')
  }

  const newInvite = async () => {
    setBusy(true)
    onError('')
    setCopied(false)
    try {
      setCode((await api.inviteP2P()).code)
    } catch (e) {
      onError(errText(e))
    } finally {
      setBusy(false)
    }
  }

  if (!view || !settings) return null
  const inside = settings.joined
  const nextSlots = Math.min(64, Math.max(1, Number(slots) || 1))

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3 className="card-title">
            <Globe size={16} color="var(--cyan)" />
            Red P2P: OmniLLm de otros sitios
          </h3>
          <p className="section-subtitle">
            Compartes el modelo de este equipo con los miembros de la red y puedes usar los suyos. Primero se usan tus equipos; la red,
            cuando están llenos o sin modelo.
          </p>
        </div>
        {inside && (
          <label className="toggle-row" style={{ gap: 10 }}>
            <span>Compartir con P2P</span>
            <input type="checkbox" checked={settings.enabled} disabled={busy} onChange={(e) => change({ enabled: e.target.checked })} />
          </label>
        )}
      </div>

      <p className="section-subtitle" style={{ marginBottom: 10 }}>
        <strong>El equipo que responde puede leer la petición entera.</strong> Las conexiones van cifradas de un equipo a otro, y lo
        confidencial (NDA) nunca sale a la red. Los miembros pueden ver tu dirección IP.
      </p>

      {view.error && (
        <div className="alert-banner" role="alert" style={{ marginBottom: 10 }}>
          {view.error}
        </div>
      )}

      {!inside ? (
        <>
          <div className="two-col">
            <div className="field">
              <label htmlFor="p2p-invitacion">Código de invitación</label>
              <input id="p2p-invitacion" className="input mono" autoComplete="off" value={invite} onChange={(e) => setInvite(e.target.value)} />
              <div className="section-subtitle">Te lo da quien administra la red. Sirve una vez, durante 7 días.</div>
            </div>
            <div className="field">
              <label htmlFor="p2p-nombre">Nombre con el que te verán (vacío = el del equipo)</label>
              <input id="p2p-nombre" className="input" maxLength={60} value={name} onChange={(e) => setName(e.target.value)} />
            </div>
            <div className="field">
              <label htmlFor="p2p-servidor">Servidor de la red</label>
              <input id="p2p-servidor" className="input mono" placeholder={settings.server} value={server} onChange={(e) => setServer(e.target.value)} />
            </div>
          </div>
          <button className="btn btn-primary" type="button" disabled={busy || !invite.trim()} onClick={join}>
            <Globe size={14} /> {busy ? 'Entrando…' : 'Entrar y compartir'}
          </button>
        </>
      ) : (
        <>
          <div style={{ display: 'flex', gap: 14, alignItems: 'flex-end', flexWrap: 'wrap', margin: '10px 0' }}>
            <span className={`pill ${view.connected ? 'ok' : settings.enabled ? 'warn' : ''}`}>
              {view.connected ? 'conectado a la red' : settings.enabled ? 'conectando…' : 'en pausa'}
            </span>
            <span className="section-subtitle">
              {view.sharing.model ? (
                <>
                  {view.connected ? 'Compartes' : 'Compartirás'} <span className="mono">{view.sharing.model}</span> · atendiendo {view.sharing.serving} de {view.sharing.slots}
                </>
              ) : (
                'Ahora no hay ningún modelo local que compartir.'
              )}
            </span>
            <label className="toggle-row" style={{ gap: 10 }}>
              <span>Peticiones de otros a la vez</span>
              <input className="input mono" type="number" min={1} max={64} style={{ width: 70, padding: '4px 8px' }} value={slots} disabled={busy}
                onChange={(e) => setSlots(e.target.value)}
                onBlur={() => (nextSlots !== settings.share_slots ? change({ share_slots: nextSlots }) : setSlots(String(nextSlots)))} />
            </label>
            <label className="toggle-row" style={{ gap: 10 }}>
              <span>Usar solo equipos con mi mismo modelo</span>
              <input type="checkbox" checked={settings.same_model} disabled={busy} onChange={(e) => change({ same_model: e.target.checked })} />
            </label>
          </div>

          {view.members.length > 0 && (
            <div className="table-wrap" style={{ marginBottom: 14 }}>
              <table>
                <thead>
                  <tr>
                    <th>Equipo</th>
                    <th>Estado</th>
                    <th>Modelo</th>
                    <th>Te ha atendido</th>
                    <th>Le has atendido</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {view.members.map((m) => {
                    const state = memberState(m)
                    return (
                      <tr key={m.id} style={{ opacity: m.online ? 1 : 0.55 }}>
                        <td>
                          {m.name || m.id.slice(0, 12)} {m.me && <span className="pill">este equipo</span>} {m.admin && <span className="pill info">administra</span>}
                          <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>{m.id.slice(0, 12)}</div>
                        </td>
                        <td>
                          <span className={`pill ${state.tone}`}>{state.text}</span>
                        </td>
                        <td className="mono" style={{ fontSize: 12 }}>{m.model || '—'}</td>
                        <td className="mono">{m.me ? '—' : m.used}</td>
                        <td className="mono">{m.me ? '—' : m.given}</td>
                        <td>
                          {view.admin && !m.me && (
                            <button className="btn btn-sm btn-danger" type="button" disabled={busy || !view.connected}
                              onClick={() => {
                                if (window.confirm(`¿Expulsar a «${m.name || m.id.slice(0, 12)}» de la red? Necesitará otra invitación para volver.`)) run(() => api.expelP2P(m.id))
                              }}>
                              Expulsar
                            </button>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
          )}

          {code && (
            <div className="toggle-row" role="status" style={{ marginBottom: 10 }}>
              <span>
                Invitación para un solo equipo, válida 7 días: <strong className="mono">{code}</strong>
              </span>
              <button className="btn btn-sm" type="button" onClick={() => navigator.clipboard?.writeText(code).then(() => setCopied(true)).catch(() => {})}>
                <Copy size={12} /> {copied ? 'Copiada' : 'Copiar'}
              </button>
            </div>
          )}
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            {view.admin && (
              <button className="btn" type="button" disabled={busy || !view.connected} onClick={newInvite}>
                <UserPlus size={14} /> Invitar a un equipo
              </button>
            )}
            <button className="btn" type="button" disabled={busy || !view.connected}
              onClick={() => {
                if (window.confirm('¿Salir de la red? Para volver necesitarás otra invitación. Para parar un rato basta con dejar de compartir.')) run(() => api.leaveP2P())
              }}>
              <LogOut size={14} /> Salir de la red
            </button>
          </div>
        </>
      )}
    </div>
  )
}
