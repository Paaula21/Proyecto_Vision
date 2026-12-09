# Receta de entrenamiento original

Código de la PR #28, commit `96415e7f2d57e9154a119f93fd964caeaa0c1ac1`,
copiado desde `colab_vision/team_g3_recortes/team_g3` para completar las
trayectorias históricas sin reemplazar los archivos de trabajo existentes.
Los archivos Python originales no se modifican. Se añaden `__init__.py` para
que el subprocess importe sus propios módulos y su protocolo de partición.

`analysis.continuacion_epocas` usa esta receta para naranja y limón, conserva
las trayectorias completas de manzana y pera y no modifica los pesos de origen.
