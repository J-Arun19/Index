import os
import uuid
from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename
from backend.config import Config
from backend.core.validator import validate_media_file

from backend.utils.security import generate_signed_media_token

_UPLOAD_OWNERS = {}

def get_upload_owner(file_id: str):
    return _UPLOAD_OWNERS.get(str(file_id))

def set_upload_owner(file_id: str, user_id: str):
    if file_id and user_id:
        _UPLOAD_OWNERS[str(file_id)] = str(user_id)

upload_bp = Blueprint('upload', __name__)

@upload_bp.route('/upload', methods=['POST'])
def upload_file():
    # 1. Check if the post request has the file part
    if 'file' not in request.files:
        return jsonify({
            'status': 'error',
            'error': 'No file part in the request'
        }), 400
        
    file = request.files['file']
    
    # 2. Check if the user submitted an empty form / no file selected
    if file.filename == '':
        return jsonify({
            'status': 'error',
            'error': 'No selected file'
        }), 400
        
    # 3. Validate file using core validator (extension + signature check)
    is_valid, media_type, error_msg, detected_mime = validate_media_file(file)
    
    if not is_valid:
        return jsonify({
            'status': 'error',
            'error': error_msg or 'Invalid file format'
        }), 400
        
    # 4. Generate unique file ID and save the file securely
    try:
        # Create UPLOAD_FOLDER if it doesn't exist
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        
        file_id = str(uuid.uuid4())
        original_name = secure_filename(file.filename)
        
        # If secure_filename returns empty (e.g. filename was only non-ascii or special chars)
        if not original_name:
            original_name = f"uploaded_file_{file_id}"
            
        saved_filename = f"{file_id}_{original_name}"
        save_path = os.path.join(Config.UPLOAD_FOLDER, saved_filename)
        
        # Save file to disk
        file.save(save_path)

        # Record ownership if user context is provided
        from backend.utils.auth import get_bearer_token, verify_token
        bearer = get_bearer_token(request)
        user_id = None
        if bearer:
            is_valid, user_info, _ = verify_token(bearer)
            if is_valid and user_info:
                user_id = user_info.get('id')
        if not user_id:
            user_id = request.form.get('user_id') or request.headers.get('X-User-ID') or request.args.get('user_id')
        if not user_id and 'user' in request.form:
            try:
                import json
                u_obj = json.loads(request.form['user'])
                if isinstance(u_obj, dict):
                    user_id = u_obj.get('id')
            except Exception:
                pass

        if user_id:
            set_upload_owner(file_id, str(user_id))

        signed_token = generate_signed_media_token(file_id, user_id=user_id)
        media_url = f"/api/analysis/uploads/{saved_filename}?token={signed_token}"
        
        # Return success JSON response
        return jsonify({
            'status': 'success',
            'id': file_id,
            'media_id': file_id,
            'media_type': media_type,
            'filename': original_name,
            'saved_filename': saved_filename,
            'mime_type': detected_mime,
            'media_url': media_url,
            'token': signed_token,
        }), 200
        
    except Exception as e:
        return jsonify({
            'status': 'error',
            'error': f'Failed to save file: {str(e)}'
        }), 500
