import os
import uuid
from abc import ABC, abstractmethod
from app.core.config import settings

class StorageProvider(ABC):
    """
    Abstract interface for managing physical file transactions.
    Supports future swap-outs to cloud objects systems (e.g. AWS S3, Supabase Storage)
    """
    @abstractmethod
    def save_file(self, content: bytes, filename: str) -> str:
        """
        Save binary contents and return file path or storage reference.
        """
        pass

    @abstractmethod
    def delete_file(self, file_path: str) -> bool:
        """
        Remove binary files from the storage engine.
        """
        pass


class LocalStorageProvider(StorageProvider):
    """
    Standard Local File System Storage Provider for development environments.
    """
    def __init__(self, base_dir: str = settings.STORAGE_DIR):
        self.base_dir = base_dir
        # Guarantee parent storage directory existence
        os.makedirs(self.base_dir, exist_ok=True)

    def save_file(self, content: bytes, filename: str) -> str:
        # Extract extension and generate a random UUID filename to prevent traversal attacks
        _, ext = os.path.splitext(filename)
        safe_name = f"{uuid.uuid4().hex}{ext.lower()}"
        
        # Resolve target path securely
        file_path = os.path.abspath(os.path.join(self.base_dir, safe_name))
        
        # Write binary file
        with open(file_path, "wb") as f:
            f.write(content)
            
        # Return path (standardized with forward slashes for cross-platform support)
        return file_path.replace(os.sep, '/')

    def delete_file(self, file_path: str) -> bool:
        try:
            # Clean path lookup
            normalized_path = os.path.abspath(file_path)
            
            # Prevent deleting files outside base storage directory
            base_abs = os.path.abspath(self.base_dir)
            if not normalized_path.startswith(base_abs):
                print(f"Path traversal deletion attempt blocked: {file_path}")
                return False
                
            if os.path.exists(normalized_path):
                os.remove(normalized_path)
                return True
        except Exception as e:
            print(f"Failed to delete local file {file_path}: {e}")
        return False
