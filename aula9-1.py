import cv2
import numpy as np

img = np.zeros((480, 640,3), dtype = np.uint8)
print(f"Shape: {img.shape}")

img[0:240, 0:320] = (255,0,0)#azul
img[0:240, 320:640] = (0,255,0)#verde
img[240:, 0:320] = (0,0,255)#vermelho
img[240:, 320:] = (128,128,128)#cinza

cv2.circle(img,(320,240),80,(255,255,0),thickness=3)
cv2.rectangle(img,(100,100),(250,200),(255,255,255),thickness=2)
cv2.line(img,(0,0),(640,480),(0,255,255),thickness=2)
cv2.putText(img, "computação grafica - unifg",
            (160,460), cv2.FONT_HERSHEY_SIMPLEX,
            0.8,(255,255,255),2)
# — Salvar
cv2.imwrite('/tmp/aula09_basico.png', img)
print('Salva em /tmp/aula09_basico.png')

# — Exibir (se tiver display)
cv2.imshow('Imagem', img)
cv2.waitKey(0)
cv2.destroyAllWindows()

import cv2
import numpy as np

# — Ler imagem
img = cv2.imread('/tmp/render-cg.png')  # render do Blender

if img is None:
    # Criar imagem sintética para o lab
    img = np.random.randint(0, 255, (540, 960, 3), dtype=np.uint8)
    cv2.imwrite('/tmp/render-cg.png', img)
    img = cv2.imread('/tmp/render-cg.png')

print(f'Shape: {img.shape}')       # (altura, largura, 3)
print(f'Dtype: {img.dtype}')      # uint8
print(f'Min/Max: {img.min()}/{img.max()}')

# — Recortar (crop)
recorte = img[100:300, 200:500]   # [y_ini:y_fim, x_ini:x_fim]
cv2.imwrite('/tmp/crop.png', recorte)

# — Redimensionar
pequena = cv2.resize(img, (320, 180))
grande = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_CUBIC)
cv2.imwrite('/tmp/pequena.png', pequena)

# — Espelhar
flip_h = cv2.flip(img, 1)  # horizontal (1), vertical (0), ambos (-1)

# — Converter espaço de cor
cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
hsv   = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
rgb   = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # para matplotlib

print(f'\nCinza shape: {cinza.shape}')  # (h, w) - 1 canal
print(f'HSV shape: {hsv.shape}')       # (h, w, 3) - H, S, V

# — Histograma de canais
for i, canal in enumerate(['Azul (B)', 'Verde (G)', 'Vermelho (R)']):
    hist = cv2.calcHist([img], [i], None, [256], [0, 256])
    print(f'Canal {canal}: máx={hist.max():.0f} no valor={hist.argmax()}')

import cv2
import numpy as np

img = cv2.imread('/tmp/render-cg.png')
if img is None:
    # Criar imagem de teste com formas geométricas
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.rectangle(img, (50, 50), (300, 300), (200, 100, 50), -1)
    cv2.circle(img, (450, 240), 120, (50, 150, 200), -1)
    cv2.imwrite('/tmp/render-cg.png', img)

cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# — Filtros de Suavização
blur_gauss = cv2.GaussianBlur(img, (15, 15), 0)   # suaviza gradualmente
blur_mediana = cv2.medianBlur(img, 15)            # remove ruído "sal e pimenta"
blur_box = cv2.blur(img, (15, 15))                # média simples

# — Detecção de Bordas
# Canny: detecta bordas por gradiente
bordas = cv2.Canny(cinza, threshold1=50, threshold2=150)

# Sobel: gradiente em X e Y separados
sobel_x = cv2.Sobel(cinza, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(cinza, cv2.CV_64F, 0, 1, ksize=3)

magnitude_grad = np.sqrt(sobel_x*2 + sobel_y*2)
magnitude_grad = cv2.normalize(
    magnitude_grad, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U
)

# — Salvar comparação
comparacao = np.hstack([
    img,
    blur_gauss,
    cv2.cvtColor(bordas, cv2.COLOR_GRAY2BGR),
    cv2.cvtColor(magnitude_grad, cv2.COLOR_GRAY2BGR)
])

cv2.imwrite('/tmp/comparacao_filtros.png', comparacao)
print('Comparação salva em /tmp/comparacao_filtros.png')
print(f'Imagem final: {comparacao.shape[1]}x{comparacao.shape[0]}')