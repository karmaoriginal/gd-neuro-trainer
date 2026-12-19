# GD Neuro Trainer

Puente local para entrenar una red neuronal que aprenda a jugar Geometry Dash.

El mod envía observaciones del jugador y de los objetos cercanos a un entrenador
Python que corre en el mismo teléfono (Termux) por `127.0.0.1:8765`, y aplica la
acción que la red devuelve: soltar o mantener el salto.

Por defecto solo controla el salto en **modo práctica**. Úsalo para experimentar
y entrenar, no para records ni leaderboards.
