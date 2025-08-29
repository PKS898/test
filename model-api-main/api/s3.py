import os

import s3fs
from huggingface_hub import snapshot_download


def huggingmirror_to_local(repo_id, s3_path, local_path=None):
    if local_path is None:
        local_path = os.path.abspath(os.path.dirname('.'))

    s3 = s3fs.S3FileSystem(
        anon=False,
        key=os.getenv('S3_ACCESS_KEY'),
        secret=os.getenv('S3_SECRET_KEY'),
        endpoint_url=os.getenv('S3_ENDPOINT_URL', "http://rook-ceph-rgw-ceph-objectstore.rook-ceph.svc.cluster.local"),
        use_ssl=os.getenv('S3_USE_SSL', 'false').lower() == 'true',
        client_kwargs={'region_name': os.getenv('S3_REGION', 'ru-1')}
    )
    # Downloads from mirror to a local directory.
    s3_url = s3_path + "models--" + repo_id.replace("/", "--")
    s3.get(s3_url, lpath=local_path, recursive=True)


def download_from_huggingface(repo_id, local_path=None, token=None):
    """
    Загружает модель из HuggingFace Hub напрямую.
    
    Args:
        repo_id: ID репозитория на HuggingFace (например "lab-ii/coqui-xttsv2-sah")
        local_path: Локальный путь для сохранения модели
        token: HuggingFace токен для авторизации
    
    Returns:
        Путь к загруженной модели
    """
    if local_path is None:
        local_path = os.path.abspath(os.path.dirname('.'))
    
    # Создаем путь в формате похожем на S3 для совместимости
    model_dir = os.path.join(local_path, f"models--{repo_id.replace('/', '--')}")
    
    # Загружаем модель из HuggingFace
    snapshot_download(
        repo_id=repo_id,
        local_dir=model_dir,
        token=token,
        local_dir_use_symlinks=False
    )
    
    return model_dir
