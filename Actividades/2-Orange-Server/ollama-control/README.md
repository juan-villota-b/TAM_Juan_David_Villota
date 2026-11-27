# ollama-control

Control mínimo para encender y apagar Ollama en el PC cuando la página del RAG
en la Orange Pi lo pide. Ollama queda `disabled` y `stopped` por defecto: este
servicio no lo arranca al boot, solo bajo demanda con un lease.

## Endpoints

| Método | Ruta | Uso |
| --- | --- | --- |
| `GET` | `/status` | `active`, `ollama`, `remaining`, `lease` (requiere token). |
| `POST` | `/start` | `systemctl start ollama` y abre un lease. |
| `POST` | `/heartbeat` | Renueva el lease. |
| `POST` | `/stop` | `systemctl stop ollama` y cierra el lease. |

Todos exigen `X-Control-Token`. El watchdog detiene Ollama si el lease vence sin
latido.

## Instalación

```bash
go build -o ollama-control .
sudo install -m 0755 ollama-control /usr/local/bin/ollama-control
sudo install -m 600 ollama-control.env.example /etc/ollama-control.env
# editar /etc/ollama-control.env con el token real
sudo install -m 644 ollama-control.service /etc/systemd/system/ollama-control.service
sudo install -m 644 ollama.override.conf /etc/systemd/system/ollama.service.d/override.conf
sudo systemctl daemon-reload
sudo systemctl enable --now ollama-control
sudo systemctl disable --now ollama
```

Ollama escucha en la IP de Tailscale (`OLLAMA_HOST`) y el control también. No
publiques el puerto 8011 fuera de la tailnet. El token se comparte con
`rag.env` de la Pi como `RAG_LOCAL_CONTROL_TOKEN`.
