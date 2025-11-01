# Instrucciones para Push a GitHub

## Opción 1: GitHub CLI (Recomendado)

```bash
# Instalar GitHub CLI
sudo apt install gh

# Autenticarte
gh auth login

# Hacer push
cd ~/dev/applio
git push -u origin jetson
git push origin main
```

## Opción 2: Personal Access Token (PAT)

1. Ve a https://github.com/settings/tokens
2. Genera un nuevo token (classic) con permisos `repo`
3. Copia el token
4. Usa este comando (reemplaza TOKEN con tu token):

```bash
cd ~/dev/applio
git remote set-url origin https://TOKEN@github.com/oscarklee/Applio.git
git push -u origin jetson
git push origin main
```

## Opción 3: SSH Key

```bash
# Generar SSH key si no tienes
ssh-keygen -t ed25519 -C "tu-email@ejemplo.com"

# Copiar la clave pública
cat ~/.ssh/id_ed25519.pub

# Agregar la clave en https://github.com/settings/keys
# Luego:
cd ~/dev/applio
git remote set-url origin git@github.com:oscarklee/Applio.git
git push -u origin jetson
git push origin main
```

## Estado Actual

✅ Repo reorganizado correctamente
✅ Branch `jetson` creado con todos los cambios
✅ Branch `main` limpio (original)
⏳ Pendiente: Push a GitHub

### Branches:
- `main`: Applio original sin modificaciones
- `jetson`: Applio con optimizaciones TensorRT + ONNX para Jetson Orin Nano

### Después del push:

```bash
# Trabajar siempre en branch jetson
git checkout jetson

# Para futuros commits:
git add .
git commit -m "tu mensaje"
git push
```

