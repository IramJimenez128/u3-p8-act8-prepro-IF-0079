import cv2
import numpy as np
#Iram Jimenez NC = 0079
img = cv2.imread('nadador.jpg', cv2.IMREAD_COLOR)
cv2.imshow('Nadador Iram Jimenez NC = 0079', img)
cv2.waitKey(0) 
import cv2
import numpy as np

# 1. Cargar la imagen
img = cv2.imread("nadador.jpg")

if img is None:
    raise FileNotFoundError("No se pudo cargar 'nadador.jpg'. Verifica que esté en la misma carpeta.")

# 2. Extraer cada canal en escala de grises (matriz 2D)

solo_azul = np.zeros_like(img); solo_azul[:, :, 0] = img[:, :, 0]
solo_verde = np.zeros_like(img); solo_verde[:, :, 1] = img[:, :, 1]
solo_rojo = np.zeros_like(img); solo_rojo[:, :, 2] = img[:, :, 2]
# 3. Mostrar los 3 puertos en ventanas separadas
cv2.imshow("Puerto azul nadador Iram Jimenez NC = 0079", solo_azul)
cv2.imshow("Puerto verde nadador Iram Jimenez NC = 0079", solo_verde)
cv2.imshow("Puerto rojo nadador Iram Jimenez NC = 0079", solo_rojo)

# Esperar a que presiones cualquier tecla y cerrar ventanas
cv2.waitKey(0)
cv2.destroyAllWindows()
gray = cv2.imread('nadador.jpg', cv2.IMREAD_GRAYSCALE)
cv2.imshow("Escala de grises nadador Iram Jimenez NC = 0079", gray)
cv2.waitKey(0) 
# 2. Convertir a escala de grises y ecualizar el histograma (mejora mucho la detección)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.equalizeHist(gray)

img = cv2.imread('nadador.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.equalizeHist(gray)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eyes_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# 1. Subimos minNeighbors a 8 y minSize a (80, 80) para descartar burbujas pequeñas
# Usamos outputRejectLevels=True para obtener el nivel de confianza (weights)
faces_detected, reject_levels, level_weights = face_cascade.detectMultiScale3(
    gray,
    scaleFactor=1.08,
    minNeighbors=8,
    minSize=(80, 80),
    outputRejectLevels=True
)

if len(faces_detected) > 0:
    # 2. Nos quedamos únicamente con la detección con MAYOR peso/confianza
    best_idx = level_weights.argmax()
    (x, y, w, h) = faces_detected[best_idx]
    
    # Dibujamos solo la cara ganadora
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Detección de ojos dentro de la cara ganadora
    roi_gray = gray[y:y+h, x:x+w]
    roi_color = img[y:y+h, x:x+w]
    
    eyes = eyes_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=6)
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)
else:
    print("No se detectaron rostros.")

cv2.imshow("Deteccion de caras Iram Jimenez NC = 0079", img)
cv2.waitKey(0)
# Extraer el tamaño de la misma imagen que vas a rotar
rows, cols = img.shape[:2]

angle = 15  # Cambia este valor por los grados que quieras rotar (positivo = antihorario, negativo = horario)
M = cv2.getRotationMatrix2D((cols / 2, rows / 2), angle, 1)

face_rotated = cv2.warpAffine(img, M, (cols, rows))

cv2.imshow("Rostro Rotado Iram Jimenez NC = 0079", face_rotated)
cv2.waitKey(0)
import cv2

# Suponiendo que ya tienes 'img' (o 'img_rotated') y 'gray' preparados:
faces_detected, reject_levels, level_weights = face_cascade.detectMultiScale3(
    gray,
    scaleFactor=1.08,
    minNeighbors=6,       # Bajamos de 8 a 6 para que sí detecte el rostro rotado
    minSize=(60, 60),     # Bajamos de 80 a 60 por si la cara se ve un poco más chica
    outputRejectLevels=True
)

# TODO el recorte debe ir DENTRO de este 'if'
if len(faces_detected) > 0:
    best_idx = level_weights.argmax()
    (x, y, w, h) = faces_detected[best_idx]
    
    # (Opcional) Si vas a recortar la cara limpia, dibuja el rectángulo DESPUÉS de recortar
    # para que el cuadro verde no salga en 'nadador.jpg'
    
    p = 20
    alto, ancho = img.shape[:2]

    y1 = max(0, y - p + 1)
    y2 = min(alto, y + h + p)
    x1 = max(0, x - p + 1)
    x2 = min(ancho, x + w + p)

    recorte = img[y1:y2, x1:x2]

    if recorte.size > 0:
        cv2.imwrite('nadador1.jpg', recorte)
        print("Imagen recortada y guardada como nadador.jpg")
        cv2.imshow("Rostro recortado Iram Jimenez NC = 0079", recorte)
    else:
        print("Error: El recorte quedó vacío.")
else:
    print("No se detectaron rostros. Prueba bajar minNeighbors a 5.")

cv2.waitKey(0)
# Redimensionar el recorte a 200x200 píxeles
recorte_resized = cv2.resize(recorte, (100, 100), interpolation=cv2.INTER_LINEAR)

cv2.imwrite('nadador_resized.jpg', recorte_resized)
cv2.imshow("Rostro redimensionado Iram Jimenez NC = 0079", recorte_resized)
# 1. Cargar la imagen (en escala de grises o a color)
img = cv2.imread('nadador.jpg')

# Verificar que la imagen se cargó correctamente
if img is None:
    raise FileNotFoundError("No se pudo cargar la imagen. Verifica la ruta.")

# 2. Crear la matriz destino con la misma forma que 'img' y tipo uint8
# (Si la redimensionas antes a 300x300, entonces sí usa (300, 300))
norm_img = np.zeros_like(img, dtype=np.uint8)

# 3. Normalizar los valores de píxeles al rango [0, 255]
norm_img = cv2.normalize(img, norm_img, 0, 255, cv2.NORM_MINMAX)

# 4. Mostrar y guardar el resultado
cv2.imshow('Imagen Normalizada Iram Jimenez NC = 0079', norm_img)
cv2.imwrite('imagen_normalizada.jpg', norm_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
print("Iram Jimenez NC = 0079")