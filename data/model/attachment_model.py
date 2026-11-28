# Limite local de upload. O servidor outfit valida o seu próprio limite ao ler a foto.
MAX_PHOTO_BYTES = 20 * 1024 * 1024
MAX_ATTACHMENT_DATA_LENGTH = 4 * ((MAX_PHOTO_BYTES + 2) // 3)
