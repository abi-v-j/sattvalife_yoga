import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from django.core.asgi import get_asgi_application

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'project.settings')

app = get_asgi_application()