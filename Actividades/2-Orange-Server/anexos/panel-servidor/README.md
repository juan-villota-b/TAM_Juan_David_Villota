# Panel de monitoreo del servidor

Anexo de contexto: es el panel que muestra el estado de la Orange Pi 4A y el que
sirve de prueba de que el host está sano. **No forma parte de la actividad de
TAM**, pero se incluye porque es la infraestructura donde corre `tam-labs`.

## Qué muestra

- CPU global y por núcleo, frecuencia, governor y carga.
- Memoria, swap zram, buffers y caché.
- Filesystems, uso y tasas de lectura/escritura.
- Top 8 procesos por CPU y por memoria, con PID, usuario, RSS e hilos.
- Interfaces con IP, MAC y tráfico; estado operacional real (`carrier`).
- WiFi: SSID, frecuencia, dBm y bitrate; latencia a gateway e internet.
- 6 zonas térmicas y el PMIC AXP2202 con sus 10 raíles (setpoints).
- Servicios systemd, contenedores Docker, peers de Tailscale.
- Sesiones, SSH, actualizaciones pendientes, USB y dispositivos de bloque.

## Cómo está hecho

Igual que `tam-labs`: un binario de Go con los assets embebidos, sin framework de
frontend ni CDN.

```
panel-servidor/
├── main.go        rutas, WebSocket, gzip, assets embebidos
├── metrics.go     colectores y snapshot
├── go.mod/go.sum  gopsutil + gorilla/websocket
└── static/        HTML, CSS, JS y fuentes Plex
```

- Telemetría por WebSocket en frames binarios gzip; el navegador los descomprime
  con `DecompressionStream`.
- Colectores con frecuencias distintas: 2 s para CPU/red, 4 s procesos, 20 s
  servicios/Docker/Tailscale, 60 s periféricos, 1 h actualizaciones.
- Modo idle: si no hay pestañas conectadas, apaga los colectores pesados y baja
  el baseline a una lectura cada 15 s.
- Ping/pong cada 25 s para cerrar conexiones zombie.
- Snapshot completo: ~1,7 KB comprimido, generado en ~9 ms.

## Dónde corre

| | |
| --- | --- |
| Unidad | `orangepi-status.service` (systemd, `Restart=always`) |
| Usuario | `status` |
| Escucha | `127.0.0.1:8002` |
| Publicación | Caddy, raíz del puerto 80 |
| Acceso | `http://<lan-ip>/` · `http://<tailnet-ip>/` |

## Compilar y desplegar

```bash
GOOS=linux GOARCH=arm64 CGO_ENABLED=0 go build -trimpath -ldflags "-s -w" \
    -o orangepi-status .

sudo install -m 0755 orangepi-status /srv/apps/status/
sudo systemctl restart orangepi-status
```

## Costo medido

| | |
| --- | --- |
| Memoria residente | 10–14 MB |
| CPU mirando el panel | ~6 % de un núcleo (0,8 % del sistema) |
| CPU sin nadie mirando | ~0,1 % del sistema |
| Snapshot gzip | ~1,7 KB en ~9 ms |

## Endpoints

| Ruta | Contenido |
| --- | --- |
| `/` | Interfaz |
| `/ws` | WebSocket con frames gzip |
| `/api/snapshot` | Snapshot JSON (soporta `Content-Encoding: gzip`) |
| `/health` | `{"status":"ok","watchers":N}` |
