import React, { useCallback, useEffect, useRef, useState } from 'react'
import { Plus, Radar, Save, Share2, Star, Trash2 } from 'lucide-react'
import { api } from '../api'
import { GatewayNodeDraft, GatewayNodeFound, GatewayNodeSettings, GatewayNodeView, GatewayNodesView, PairingRequest } from '../types'

const REFRESH_MS = 3000
const PAIRING_MS = 2000
const EMPTY: GatewayNodeDraft = { id: '', name: '', base_url: '', api_key: '', slots: null, enabled: true }

/** `482913` → `482 913` */
const shownCode = (code: string) => `${code.slice(0, 3)} ${code.slice(3)}`

function errText(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/** `LUIS-PC` → `luis-pc`, without repeating one already used. */
function freeId(name: string, used: string[]): string {
  const base = name.toLowerCase().replace(/[^a-z0-9_-]+/g, '-').replace(/^[-_]+|-+$/g, '').slice(0, 36) || 'nodo'
  let id = base
  for (let n = 2; used.includes(id) || id === 'local'; n++) id = `${base}-${n}`
  return id
}

function Occupation({ active, slots }: { active: number; slots: number }) {
  const share = Math.min(1, active / Math.max(1, slots))
  return (
    <div style={{ minWidth: 90 }}>
      <span className="mono" style={{ fontSize: 12 }}>
        {active} de {slots}
      </span>
      <div style={{ height: 5, borderRadius: 3, background: 'rgba(127,127,127,0.25)', marginTop: 3 }}>
        <div
          style={{
            height: '100%',
            width: `${share * 100}%`,
            borderRadius: 3,
            background: share >= 1 ? 'var(--amber, #a66b00)' : 'var(--cyan)',
          }}
        />
      </div>
    </div>
  )
}

/** The other OmniLLm of the local network that serve part of this router's requests. */
export function NodesCard({ onError }: { onError: (msg: string) => void }) {
  const [view, setView] = useState<GatewayNodesView | null>(null)
  const [found, setFound] = useState<GatewayNodeFound[] | null>(null)
  const [searching, setSearching] = useState(false)
  const [draft, setDraft] = useState<GatewayNodeDraft | null>(null)
  const [editing, setEditing] = useState(false)
  const [kind, setKind] = useState<GatewayNodeFound['kind']>('omnillm')
  const [certificate, setCertificate] = useState('')
  const [busy, setBusy] = useState(false)
  const searched = useRef(false)
  const [asked, setAsked] = useState<{ id: string; name: string; code: string } | null>(null)

  const load = useCallback(async () => {
    try {
      setView(await api.getGatewayNodes())
    } catch (e) {
      onError(errText(e))
    }
  }, [onError])

  const search = useCallback(async () => {
    setSearching(true)
    try {
      setFound(await api.discoverGatewayNodes())
    } catch (e) {
      onError(errText(e))
    } finally {
      setSearching(false)
    }
  }, [onError])

  useEffect(() => {
    load()
    if (!searched.current) {
      searched.current = true
      search()
    }
    // Quiet: one failed refresh says nothing, the next one comes in a moment.
    const timer = setInterval(() => {
      if (!document.hidden) api.getGatewayNodes().then(setView).catch(() => {})
    }, REFRESH_MS)
    return () => clearInterval(timer)
  }, [load, search])

  const run = async (fn: () => Promise<GatewayNodesView>): Promise<boolean> => {
    setBusy(true)
    onError('')
    try {
      setView(await fn())
      return true
    } catch (e) {
      onError(errText(e))
      return false
    } finally {
      setBusy(false)
    }
  }

  const settings = view?.settings
  const change = (part: Partial<GatewayNodeSettings>) =>
    settings && run(() => api.setGatewayNodeSettings({ ...settings, ...part }))

  const close = () => {
    setDraft(null)
    setEditing(false)
    setCertificate('')
  }

  const add = (f?: GatewayNodeFound) => {
    close()
    setKind(f?.kind ?? 'omnillm')
    setCertificate(f?.fingerprint ?? '')
    setDraft({
      ...EMPTY,
      id: f ? freeId(f.name || f.host, (view?.nodes || []).map((n) => n.id)) : '',
      name: f && f.name !== 'localhost' ? f.name : '',
      base_url: f?.base_url ?? '',
    })
  }

  const edit = (n: GatewayNodeView) => {
    close()
    setKind(n.base_url.startsWith('https://') ? 'plataforma' : 'omnillm')
    setEditing(true)
    setDraft({ id: n.id, name: n.name, base_url: n.base_url, api_key: '', slots: n.slots, enabled: n.enabled })
  }

  const save = async () => {
    if (!draft) return
    const ok = await run(async () => {
      const node = { ...draft, id: draft.id.trim().toLowerCase(), base_url: draft.base_url.trim(), api_key: draft.api_key.trim() }
      const previous = view?.nodes.find((n) => n.id === node.id)
      if (!editing && previous) throw new Error(`Ya hay un nodo «${node.id}».`)
      // Its certificate, when it is new or its address changed: what it shows from now on must be this one.
      if (node.base_url.startsWith('https://') && previous?.base_url !== node.base_url) {
        const shown = await api.getGatewayNodeCertificate(node.base_url)
        if (certificate !== shown.fingerprint) {
          setCertificate(shown.fingerprint)
          throw new Error('Compara la huella del certificado con la de ese equipo y pulsa otra vez para guardarlo.')
        }
        node.ca_pem = shown.ca_pem
      }
      return api.saveGatewayNode(node)
    })
    if (ok) {
      close()
      setFound((list) => list?.map((f) => (f.base_url === draft.base_url ? { ...f, added: true } : f)) ?? null)
    }
  }

  const toggle = (n: GatewayNodeView) =>
    run(() => api.saveGatewayNode({ id: n.id, name: n.name, base_url: n.base_url, api_key: '', slots: n.slots, enabled: !n.enabled }))

  const star = (id: string) => (
    <button
      type="button"
      className="btn btn-sm"
      disabled={busy || settings?.primary === id}
      onClick={() => change({ primary: id })}
      aria-label={settings?.primary === id ? 'Nodo primario' : 'Poner como primario'}
      title={settings?.primary === id ? 'Nodo primario' : 'Poner como primario'}
      style={settings?.primary === id ? { opacity: 1 } : undefined}
    >
      <Star size={13} color="var(--cyan)" fill={settings?.primary === id ? 'var(--cyan)' : 'none'} />
    </button>
  )

  const pair = async (base_url: string) => {
    close()
    setAsked(null)
    setBusy(true)
    onError('')
    try {
      setAsked(await api.pairGatewayNode(base_url))
    } catch (e) {
      onError(errText(e))
    } finally {
      setBusy(false)
    }
  }

  // Waiting for the other machine's yes.
  useEffect(() => {
    if (!asked) return
    let stopped = false
    let timer: ReturnType<typeof setTimeout>
    const check = async () => {
      try {
        const { status } = await api.checkGatewayPairing(asked.id)
        if (stopped) return
        if (status === 'pending') {
          timer = setTimeout(check, PAIRING_MS)
          return
        }
        if (status === 'rejected') onError(`${asked.name || 'El otro equipo'} ha rechazado la petición.`)
        else {
          await load()
          search()
        }
      } catch (e) {
        if (stopped) return
        onError(errText(e))
      }
      setAsked(null)
    }
    timer = setTimeout(check, PAIRING_MS)
    return () => {
      stopped = true
      clearTimeout(timer)
    }
  }, [asked, load, search, onError])

  const news = (found || []).filter((f) => !f.added)
  const sharing = !!settings?.enabled && !!view?.nodes.some((n) => n.enabled)

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3 className="card-title">
            <Share2 size={16} color="var(--cyan)" />
            Nodos: otros OmniLLm de tu red
          </h3>
          <p className="section-subtitle">
            Reparte las peticiones entre este equipo y otros con OmniLLm. Para tus programas no cambia nada: siguen pidiendo{' '}
            <span className="mono">omnillm</span> a este router. Acelera varias peticiones a la vez, no una sola.
          </p>
        </div>
        <button className="btn" type="button" onClick={search} disabled={searching}>
          <Radar size={14} /> {searching ? 'Buscando…' : 'Buscar en la red'}
        </button>
      </div>

      <PairingRequests onError={onError} />

      {asked && (
        <div className="toggle-row" role="status" style={{ marginBottom: 8 }}>
          <span>
            Esperando a <strong>{asked.name || 'el otro equipo'}</strong>. Ábrele OmniLLm → Router y pulsa «Aceptar» si ves allí este
            mismo código: <strong className="mono" style={{ fontSize: 17 }}>{shownCode(asked.code)}</strong>
          </span>
          <button className="btn btn-sm" type="button" onClick={() => setAsked(null)}>
            Cancelar
          </button>
        </div>
      )}

      {news.map((f) => (
        <div key={f.base_url} className="toggle-row" style={{ marginBottom: 8 }}>
          <span>
            <strong>{f.host === '127.0.0.1' ? 'Otro en este equipo' : f.name || f.host}</strong> · {f.kind === 'plataforma' ? 'Plataforma' : 'OmniLLm'} en{' '}
            <span className="mono">{f.base_url}</span>
          </span>
          <span style={{ whiteSpace: 'nowrap' }}>
            <button className="btn btn-sm btn-primary" type="button" disabled={busy || !!asked} onClick={() => pair(f.base_url)}>
              <Plus size={12} /> Añadir
            </button>{' '}
            <button className="btn btn-sm" type="button" onClick={() => add(f)}>
              Con una clave
            </button>
          </span>
        </div>
      ))}
      {found && !searching && news.length === 0 && (
        <p className="section-subtitle">
          {found.length
            ? 'Ya has añadido todos los OmniLLm encontrados.'
            : 'No se ha encontrado otro OmniLLm. En el otro equipo, el router debe estar activo y escuchar en la red local, y su cortafuegos permitir el puerto.'}
        </p>
      )}

      {view && settings && (
        <>
          <div style={{ display: 'flex', gap: 14, alignItems: 'flex-end', flexWrap: 'wrap', margin: '10px 0' }}>
            <label className="toggle-row" style={{ gap: 10 }}>
              <span>Repartir peticiones</span>
              <input type="checkbox" checked={settings.enabled} disabled={busy} onChange={(e) => change({ enabled: e.target.checked })} />
            </label>
            <div className="field" style={{ minWidth: 290, marginBottom: 0 }}>
              <label htmlFor="nodos-modo">Cómo se reparten</label>
              <select
                id="nodos-modo"
                className="input"
                value={settings.mode}
                disabled={busy}
                onChange={(e) => change({ mode: e.target.value as GatewayNodeSettings['mode'] })}
              >
                <option value="equilibrado">Equilibrado: al menos ocupado</option>
                <option value="primario">Primario primero: al otro solo si está lleno</option>
              </select>
            </div>
            <label className="toggle-row" style={{ gap: 10 }}>
              <span>Solo nodos con el mismo modelo</span>
              <input type="checkbox" checked={settings.same_model} disabled={busy} onChange={(e) => change({ same_model: e.target.checked })} />
            </label>
          </div>

          <div className="table-wrap" style={{ marginBottom: 14 }}>
            <table>
              <thead>
                <tr>
                  <th>Primario</th>
                  <th>Nodo</th>
                  <th>Estado</th>
                  <th>Modelo</th>
                  <th>Ocupación</th>
                  <th>Atendidas</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>{star('local')}</td>
                  <td>Este equipo</td>
                  <td>
                    <span className={`pill ${view.local.running ? 'ok' : ''}`}>{view.local.running ? 'en marcha' : 'sin motor'}</span>
                  </td>
                  <td className="mono" style={{ fontSize: 12 }}>{view.local.model || '—'}</td>
                  <td>
                    <Occupation active={view.local.active} slots={view.local.total_slots} />
                  </td>
                  <td className="mono">{view.local.served}</td>
                  <td>
                    <PlacesField value={settings.local_slots} automatic={view.local.total_slots} disabled={busy} onSave={(n) => change({ local_slots: n })} />
                  </td>
                </tr>
                {view.nodes.map((n) => (
                  <tr key={n.id} style={{ opacity: n.enabled ? 1 : 0.55 }}>
                    <td>{star(n.id)}</td>
                    <td>
                      {n.name || n.id}
                      <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>{n.base_url}</div>
                    </td>
                    <td>
                      {n.online ? (
                        <span className={`pill ${n.model ? 'ok' : ''}`}>{n.model ? `en marcha · ${Math.round(n.latency_ms)} ms` : 'sin motor'}</span>
                      ) : (
                        <span className={`pill ${n.enabled ? 'err' : ''}`}>{n.error}</span>
                      )}
                    </td>
                    <td className="mono" style={{ fontSize: 12 }}>
                      {n.model || '—'}
                      {n.different_model && (
                        <div style={{ color: 'var(--amber, #a66b00)' }}>
                          {settings.same_model ? 'Distinto: no recibe peticiones' : 'Distinto al de este equipo'}
                        </div>
                      )}
                    </td>
                    <td>
                      <Occupation active={n.active} slots={n.total_slots} />
                      {n.legacy && <div className="section-subtitle">Versión antigua: solo cuenta lo que le manda este equipo</div>}
                    </td>
                    <td className="mono">{n.served}</td>
                    <td style={{ whiteSpace: 'nowrap' }}>
                      <button className="btn btn-sm" type="button" disabled={busy} onClick={() => toggle(n)}>
                        {n.enabled ? 'Pausar' : 'Activar'}
                      </button>{' '}
                      <button className="btn btn-sm" type="button" disabled={busy} onClick={() => edit(n)}>
                        Editar
                      </button>{' '}
                      <button
                        className="btn btn-sm btn-danger"
                        type="button"
                        disabled={busy}
                        aria-label={`Quitar ${n.name || n.id}`}
                        onClick={() => {
                          if (window.confirm(`¿Quitar el nodo «${n.name || n.id}»?`)) run(() => api.deleteGatewayNode(n.id))
                        }}
                      >
                        <Trash2 size={12} />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {sharing && settings.mode === 'equilibrado' && (
            <p className="section-subtitle" style={{ marginBottom: 12 }}>
              El primario desempata. Cada conversación sigue en el nodo que ya la ha leído mientras tenga hueco.
            </p>
          )}
        </>
      )}

      {draft ? (
        <>
          <div className="two-col">
            <div className="field">
              <label htmlFor="nodo-id">Id</label>
              <input id="nodo-id" className="input mono" placeholder="pc-salon" value={draft.id} disabled={editing}
                onChange={(e) => setDraft({ ...draft, id: e.target.value })} />
            </div>
            <div className="field">
              <label htmlFor="nodo-nombre">Nombre</label>
              <input id="nodo-nombre" className="input" value={draft.name} onChange={(e) => setDraft({ ...draft, name: e.target.value })} />
            </div>
            <div className="field">
              <label htmlFor="nodo-url">Dirección</label>
              <input id="nodo-url" className="input mono" placeholder="http://192.168.1.20:7870/v1" value={draft.base_url}
                onChange={(e) => {
                  setKind(e.target.value.startsWith('https://') ? 'plataforma' : 'omnillm')
                  setDraft({ ...draft, base_url: e.target.value })
                }} />
            </div>
            <div className="field">
              <label htmlFor="nodo-clave">Clave {editing ? '(vacía = conservar la actual)' : '(vacía = pedir permiso al otro equipo)'}</label>
              <input id="nodo-clave" className="input mono" type="password" autoComplete="off" placeholder={kind === 'plataforma' ? 'plk_…' : 'omk_…'}
                value={draft.api_key} onChange={(e) => setDraft({ ...draft, api_key: e.target.value })} />
              <div className="section-subtitle" style={{ marginTop: 4 }}>
                {kind === 'plataforma'
                  ? 'En ese equipo, crea una cuenta de tipo agente con `plataforma usuarios crear`: te dará su clave.'
                  : 'Créala en el OmniLLm de ese equipo: Router → Agentes y aplicaciones.'}
              </div>
            </div>
            <div className="field">
              <label htmlFor="nodo-huecos">Peticiones a la vez (vacío = las que diga el nodo)</label>
              <input id="nodo-huecos" className="input mono" type="number" min={1} max={256} value={draft.slots ?? ''}
                onChange={(e) => setDraft({ ...draft, slots: e.target.value ? Math.max(1, Number(e.target.value)) : null })} />
            </div>
            {certificate && (
              <div className="field">
                <label>Huella de su certificado</label>
                <span className="mono" style={{ fontSize: 11.5, wordBreak: 'break-all' }}>{certificate}</span>
                <div className="section-subtitle">
                  Debe ser la misma que da <span className="mono">plataforma red</span> en ese equipo.
                </div>
              </div>
            )}
          </div>
          <div style={{ display: 'flex', gap: 10, marginTop: 10 }}>
            <button className="btn btn-primary" type="button"
              onClick={() => (editing || draft.api_key.trim() ? save() : pair(draft.base_url.trim()))}
              disabled={busy || !draft.base_url.trim() || ((editing || !!draft.api_key.trim()) && !draft.id.trim())}>
              <Save size={14} /> {editing || draft.api_key.trim() ? 'Guardar nodo' : 'Pedir permiso'}
            </button>
            <button className="btn" type="button" onClick={close}>
              Cancelar
            </button>
          </div>
        </>
      ) : (
        <button className="btn" type="button" onClick={() => add()}>
          <Plus size={14} /> Añadir por dirección
        </button>
      )}
    </div>
  )
}

/** Other machines that ask to use this one's models, to accept or reject them here. */
function PairingRequests({ onError }: { onError: (msg: string) => void }) {
  const [requests, setRequests] = useState<PairingRequest[]>([])
  const [busy, setBusy] = useState(false)
  // The Plataforma asks an administrator's password again after a while.
  const [needs, setNeeds] = useState('')
  const [password, setPassword] = useState('')

  const load = useCallback(() => {
    // Quiet: an older Plataforma, or an account that can't accept them, has none to show.
    api.getPairingRequests().then(setRequests).catch(() => setRequests([]))
  }, [])
  useEffect(() => {
    load()
    const timer = setInterval(() => !document.hidden && load(), PAIRING_MS)
    return () => clearInterval(timer)
  }, [load])

  const decide = async (r: PairingRequest, decision: 'accept' | 'reject') => {
    setBusy(true)
    onError('')
    try {
      await api.decidePairing(r.id, decision, needs === r.id ? password : undefined)
      setNeeds('')
    } catch (e) {
      if (/contraseña/i.test(errText(e))) setNeeds(r.id)
      onError(errText(e))
    } finally {
      setPassword('')
      setBusy(false)
      load()
    }
  }

  return (
    <>
      {requests.map((r) => (
        <div key={r.id} className="toggle-row" role="alert" style={{ marginBottom: 8, borderColor: 'var(--cyan)' }}>
          <span>
            <strong>{r.name}</strong> (<span className="mono">{r.ip}</span>) quiere usar los modelos de este equipo. Acéptalo solo si
            allí se ve este código: <strong className="mono" style={{ fontSize: 17 }}>{shownCode(r.code)}</strong>
          </span>
          <span style={{ whiteSpace: 'nowrap' }}>
            {needs === r.id && (
              <input
                className="input"
                type="password"
                autoComplete="current-password"
                aria-label="Tu contraseña de la Plataforma"
                placeholder="Tu contraseña"
                style={{ width: 150, marginRight: 6 }}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
            )}
            <button className="btn btn-sm btn-primary" type="button" disabled={busy} onClick={() => decide(r, 'accept')}>
              Aceptar
            </button>{' '}
            <button className="btn btn-sm" type="button" disabled={busy} onClick={() => decide(r, 'reject')}>
              Rechazar
            </button>
          </span>
        </div>
      ))}
    </>
  )
}

/** How many requests this machine takes at a time; empty = what its engine was launched with. */
function PlacesField({
  value,
  automatic,
  disabled,
  onSave,
}: {
  value: number | null
  automatic: number
  disabled: boolean
  onSave: (n: number | null) => void
}) {
  const [text, setText] = useState(value?.toString() ?? '')
  useEffect(() => setText(value?.toString() ?? ''), [value])
  const next = text.trim() ? Math.min(256, Math.max(1, Number(text) || 1)) : null
  return (
    <span style={{ display: 'inline-flex', gap: 6, alignItems: 'center' }}>
      <input
        className="input mono"
        type="number"
        min={1}
        max={256}
        style={{ width: 74, padding: '4px 8px', fontSize: 12 }}
        placeholder={`auto (${automatic})`}
        aria-label="Peticiones a la vez en este equipo"
        title="Peticiones a la vez en este equipo (vacío = las del motor)"
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
      {next !== value && (
        <button className="btn btn-sm" type="button" disabled={disabled} aria-label="Guardar" onClick={() => onSave(next)}>
          <Save size={12} />
        </button>
      )}
    </span>
  )
}
