# Servidor de una red P2P de OmniLLm

Solo sirve la lista de miembros con sus modelos y los presenta entre sí. Las peticiones, las respuestas y las claves no
pasan por él (`docs/ROUTER.md`, «Red P2P»). Guarda en SQLite el id, el nombre y el papel de cada miembro, y el hash de las
invitaciones sin usar. Quién está conectado y con qué modelo solo está en memoria.

## Instalar

Detrás de un proxy con HTTPS que acepte WebSocket, en su misma red de Docker. En `.env`, junto a `compose.yml`:

```bash
P2P_HOST=p2p.ejemplo.com
P2P_RED=red_del_proxy
```

```bash
docker compose up -d --build
```

El proxy tiene que pasar `Upgrade`, `Connection` y `X-Real-IP` (la dirección real, no la que diga el cliente).

## Administrar

La primera invitación, para quien vaya a llevar la red (podrá invitar y expulsar desde OmniLLm):

```bash
docker exec omnillm-p2p python server.py invitar --admin
```

```bash
docker exec omnillm-p2p python server.py miembros
```

```bash
docker exec omnillm-p2p python server.py expulsar ID
```

Cada invitación vale para un equipo y caduca a los 7 días.
