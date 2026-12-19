# GD Neuro Trainer 🧠🟩

Mod de **Geode** + entrenador en **Python/NumPy** para enseñarle a una red
neuronal a jugar Geometry Dash, todo desde el celular (probado en diseño para
Galaxy A34, Android64, sin PC).

Cómo funciona:

```
Geometry Dash + mod (C++)  --observaciones JSON-->  Termux: train.py (DQN)
                           <-- {"action": 0|1} ---
```

- El mod lee al jugador (posición, velocidad, rotación, modo de vehículo…) y
  los 16 objetos relevantes más cercanos por delante.
- Manda eso 60 veces por segundo a `127.0.0.1:8765` (solo local, nada sale
  del teléfono).
- La red (MLP 197→256→256→2, Double DQN con replay buffer) decide soltar o
  mantener el salto.
- Recompensa: progreso del nivel + sobrevivir, −10 al morir, +50 al completar.
- Por defecto el mod **solo controla en modo práctica**. Es para entrenar y
  experimentar, no para records ni leaderboards.

## 1. Compilar el mod (GitHub Actions)

1. Crea un repo en GitHub y sube **todo** el contenido de esta carpeta
   (incluida la carpeta oculta `.github`).
2. En la pestaña **Actions** corre *Build GD Neuro Trainer (Android64)*
   (también corre solo al hacer push).
3. Descarga el artefacto `GDNeuroTrainer-Android64`; adentro va el `.geode`.
4. Copia el `.geode` a:
   `/storage/emulated/0/Android/media/com.geode.launcher/game/geode/mods/`
   y reinicia Geometry Dash con Geode.

> Versión objetivo: **GD 2.2091 / Geode v6.1.0 / Android64**.
> Si tu GD es 2.2081, cambia en `mod.json` `"geode": "v5.11.2"` y
> `"android": "2.2081"` y vuelve a compilar.

## 2. Entrenar (Termux)

```bash
pkg install python python-numpy
# entra a la carpeta del proyecto y:
bash start-trainer.sh
```

Luego en Geometry Dash:

1. Entra a un nivel fácil (Stereo Madness es buen inicio).
2. Activa **modo práctica** y **apaga los checkpoints automáticos**
   (si respawnea en un checkpoint, la red aprende desde ahí, no desde el inicio).
3. Deja el juego en primer plano. Arriba a la izquierda verás
   `NEURO: entrenando | x%`.

El entrenador guarda su cerebro en `trainer/checkpoints/gd_dqn.npz` cada
20 episodios y al salir con Ctrl+C. Al volver a correrlo, sigue donde iba.

Para verla jugar sin seguir aprendiendo (sin exploración):

```bash
bash start-trainer.sh --mode eval
```

## 3. Probar sin abrir el juego

Hay un simulador mínimo (cubo + pinchos) que habla el mismo protocolo:

```bash
python trainer/simulator.py --port 8766 &
python trainer/train.py --port 8766 --max-episodes 5
```

## Expectativas honestas

- Al principio juega pésimo: epsilon empieza en 1.0 (acciones al azar) y baja
  a 0.05 en 200 000 pasos (~1 hora a 60 decisiones/s).
- Aprender un nivel completo toma **muchos** intentos. Empieza con niveles
  fáciles y cortos; la nave y los orbes tardan más que el cubo.
- El teléfono se va a calentar y gastar batería: juego + entrenamiento a la vez.
- Si cambias de nivel, la red conserva lo aprendido, pero tendrá que adaptarse.

## Ajustes del mod (en Geode)

| Ajuste | Default | Qué hace |
| --- | --- | --- |
| Enabled | on | Arranca el puente local al entrar a un nivel |
| Practice mode only | on | Solo controla el salto en práctica |
| Local port | 8765 | Puerto en 127.0.0.1 (requiere reiniciar) |
| Decisions per second | 60 | Observaciones por segundo |
| Object lookahead | 700 | Qué tan lejos ve objetos, en unidades GD |

## Archivos

- `src/main.cpp` — el mod: hooks a PlayLayer, servidor NDJSON local.
- `trainer/train.py` — DQN en NumPy puro (sin PyTorch, pensado para Termux).
- `trainer/simulator.py` — simulador para probar el protocolo.
- `.github/workflows/build-android64.yml` — compilación en la nube.
