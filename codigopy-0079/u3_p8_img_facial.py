import cv2
import numpy as np
import math

# ==============================================================================
# PASO 1: CARGA DE IMAGEN Y AISLAMIENTO DE LOS 3 CANALES A COLOR (BGR)
# ==============================================================================
img = cv2.imread("nadador.jpg", cv2.IMREAD_COLOR)
if img is None:
    raise FileNotFoundError("No se pudo cargar 'nadador.jpg'. Verifica que esté en la carpeta.")

cv2.imshow("1. Original - Iram Jimenez NC = 0079", img)
cv2.waitKey(0)

# Crear imágenes vacías de 3 canales y asignar solo un color a cada una
solo_azul = np.zeros_like(img)
solo_azul[:, :, 0] = img[:, :, 0]   # Canal 0 = Azul

solo_verde = np.zeros_like(img)
solo_verde[:, :, 1] = img[:, :, 1]  # Canal 1 = Verde

solo_rojo = np.zeros_like(img)
solo_rojo[:, :, 2] = img[:, :, 2]   # Canal 2 = Rojo

# Mostrar los 3 puertos con su color real en ventanas separadas
cv2.imshow("1a. Puerto Azul - Iram Jimenez NC = 0079", solo_azul)
cv2.imshow("1b. Puerto Verde - Iram Jimenez NC = 0079", solo_verde)
cv2.imshow("1c. Puerto Rojo - Iram Jimenez NC = 0079", solo_rojo)
cv2.waitKey(0)

cv2.destroyAllWindows()

# ==============================================================================
# PASO 2: VERSIÓN EN ESCALA DE GRISES
# ==============================================================================
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imshow("2. Escala de Grises - Iram Jimenez NC = 0079", gray)
cv2.waitKey(0)

# ==============================================================================
# PASO 3: DETECCIÓN DE ROSTRO (DOBLE CUADRO) Y OJOS ANTES DE ROTAR
# ==============================================================================
face_cascade_1 = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
face_cascade_2 = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
eyes_cascade_goggles = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye_tree_eyeglasses.xml')
eyes_cascade_normal = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

faces_1, _, weights_1 = face_cascade_1.detectMultiScale3(
    gray, scaleFactor=1.08, minNeighbors=6, minSize=(60, 60), outputRejectLevels=True
)
faces_2, _, weights_2 = face_cascade_2.detectMultiScale3(
    gray, scaleFactor=1.08, minNeighbors=6, minSize=(60, 60), outputRejectLevels=True
)

if len(faces_1) == 0:
    raise ValueError("No se detectó ningún rostro en nadador.jpg.")

# Cuadro principal (interior)
(x, y, w, h) = faces_1[weights_1.argmax()]

# Segundo cuadro (exterior con padding para recorte)
p = 20
rows, cols = img.shape[:2]

if len(faces_2) > 0:
    (x2, y2, w2, h2) = faces_2[weights_2.argmax()]
    ext_x1, ext_y1 = max(0, min(x, x2) - p), max(0, min(y, y2) - p)
    ext_x2, ext_y2 = min(cols, max(x + w, x2 + w2) + p), min(rows, max(y + h, y2 + h2) + p)
    int_x1, int_y1, int_x2, int_y2 = x, y, x + w, y + h
else:
    ext_x1, ext_y1 = max(0, x - p), max(0, y - p)
    ext_x2, ext_y2 = min(cols, x + w + p), min(rows, y + h + p)
    int_x1, int_y1, int_x2, int_y2 = x, y, x + w, y + h

img_deteccion = img.copy()
cv2.rectangle(img_deteccion, (ext_x1, ext_y1), (ext_x2, ext_y2), (0, 255, 0), 2)
cv2.rectangle(img_deteccion, (int_x1, int_y1), (int_x2, int_y2), (0, 255, 0), 2)

# Detección de ojos buscando en la zona superior del rostro (evita falsos positivos en la boca)
roi_gray_ojos = gray[int_y1:int_y1 + int(h * 0.65), int_x1:int_x2]

# 1er intento: clasificador para gafas/goggles
eyes = eyes_cascade_goggles.detectMultiScale(roi_gray_ojos, scaleFactor=1.05, minNeighbors=3, minSize=(15, 15))

# 2do intento (respaldo): clasificador estándar si no detectó al menos 2 ojos
if len(eyes) < 2:
    eyes = eyes_cascade_normal.detectMultiScale(roi_gray_ojos, scaleFactor=1.05, minNeighbors=3, minSize=(15, 15))

# Nos quedamos con los 2 ojos más grandes/confiables si detecta de más
if len(eyes) > 2:
    eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]

for (ex, ey, ew, eh) in eyes:
    cv2.rectangle(img_deteccion, (int_x1 + ex, int_y1 + ey), (int_x1 + ex + ew, int_y1 + ey + eh), (255, 255, 255), 2)

cv2.imshow("3. Deteccion Rostro y Ojos - Iram Jimenez NC = 0079", img_deteccion)
cv2.waitKey(0)

# ==============================================================================
# PASO 4: ENDEREZAR LA IMAGEN (PRIMERO LIMPIA Y LUEGO CON DOBLE CUADRO)
# ==============================================================================
angulo = 0.0
if len(eyes) >= 2:
    eyes_sorted = sorted(eyes[:2], key=lambda e: e[0])
    (ex1, ey1, ew1, eh1) = eyes_sorted[0]
    (ex2, ey2, ew2, eh2) = eyes_sorted[1]

    ojo_izq = (int_x1 + ex1 + ew1 // 2, int_y1 + ey1 + eh1 // 2)
    ojo_der = (int_x1 + ex2 + ew2 // 2, int_y1 + ey2 + eh2 // 2)

    dy = ojo_der[1] - ojo_izq[1]
    dx = ojo_der[0] - ojo_izq[0]
    angulo = math.degrees(math.atan2(dy, dx))

print(f"Ángulo de inclinación detectado: {angulo:.2f} grados")

M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angulo, 1)
img_rotated = cv2.warpAffine(img, M, (cols, rows))

# 4a. Mostrar primero la imagen original rotada LIMPIA (sin cuadros)
cv2.imshow("4a. Original Rotada - Iram Jimenez NC = 0079", img_rotated)
cv2.waitKey(0)

# Volver a detectar los dos cuadros sobre la imagen ya enderezada
gray_rot = cv2.cvtColor(img_rotated, cv2.COLOR_BGR2GRAY)
faces_rot_1, _, weights_rot_1 = face_cascade_1.detectMultiScale3(
    gray_rot, scaleFactor=1.08, minNeighbors=6, minSize=(60, 60), outputRejectLevels=True
)
faces_rot_2, _, weights_rot_2 = face_cascade_2.detectMultiScale3(
    gray_rot, scaleFactor=1.08, minNeighbors=6, minSize=(60, 60), outputRejectLevels=True
)

if len(faces_rot_1) > 0:
    (xr, yr, wr, hr) = faces_rot_1[weights_rot_1.argmax()]
else:
    (xr, yr, wr, hr) = (x, y, w, h)

if len(faces_rot_2) > 0:
    (xr2, yr2, wr2, hr2) = faces_rot_2[weights_rot_2.argmax()]
    rec_x1, rec_y1 = max(0, min(xr, xr2) - p), max(0, min(yr, yr2) - p)
    rec_x2, rec_y2 = min(cols, max(xr + wr, xr2 + wr2) + p), min(rows, max(yr + hr, yr2 + hr2) + p)
else:
    rec_x1, rec_y1 = max(0, xr - p), max(0, yr - p)
    rec_x2, rec_y2 = min(cols, xr + wr + p), min(rows, yr + hr + p)

# 4b. Mostrar la imagen rotada CON los dos cuadros
img_rotada_cuadros = img_rotated.copy()
cv2.rectangle(img_rotada_cuadros, (rec_x1, rec_y1), (rec_x2, rec_y2), (0, 255, 0), 2)
cv2.rectangle(img_rotada_cuadros, (xr, yr), (xr + wr, yr + hr), (0, 255, 0), 2)

cv2.imshow("4b. Rotada con Doble Cuadro - Iram Jimenez NC = 0079", img_rotada_cuadros)
cv2.waitKey(0)

# ==============================================================================
# PASO 5: RECORTE USANDO EL CUADRO EXTERIOR
# ==============================================================================
cara_recortada = img_rotated[rec_y1:rec_y2, rec_x1:rec_x2].copy()

cv2.imwrite("05_recorte_nadador.jpg", cara_recortada)
cv2.imshow("5. Recorte del Cuadro Exterior - Iram Jimenez NC = 0079", cara_recortada)
cv2.waitKey(0)

# ==============================================================================
# PASO 6: REDIMENSIONAMIENTO (300x300)
# ==============================================================================
h_crop, w_crop = cara_recortada.shape[:2]
interpolacion = cv2.INTER_AREA if (w_crop > 300 or h_crop > 300) else cv2.INTER_LINEAR

cara_redimensionada = cv2.resize(cara_recortada, (300, 300), interpolation=interpolacion)
cv2.imwrite("06_redimensionada_300x300.jpg", cara_redimensionada)

cv2.imshow("6. Redimensionada 300x300 - Iram Jimenez NC = 0079", cara_redimensionada)
cv2.waitKey(0)

# ==============================================================================
# PASO 7: NORMALIZACIÓN (RANGO 0 A 255)
# ==============================================================================
norm_img = np.zeros_like(cara_redimensionada, dtype=np.uint8)
norm_img = cv2.normalize(cara_redimensionada, norm_img, 0, 255, cv2.NORM_MINMAX)
cv2.imwrite("07_normalizada_final.jpg", norm_img)

cv2.imshow("7. Normalizada Final - Iram Jimenez NC = 0079", norm_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
print("Iram Jimenez NC = 0079")