import os
import sqlite3
import cv2
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, flash
from google import genai
from pypdf import PdfReader
from dotenv import load_dotenv

# Load Environment Variables from .env file
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "fallback_default_secret_key")

# File Upload Configuration
UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Initialize Gemini AI Client securely using environment variable
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# --- DATABASE SETUP ---

def get_db_connection():
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL,
            face_encoding BLOB
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS notices (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            posted_by TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# --- AUTHENTICATION ROUTES ---

@app.route('/')
def home():
    if 'username' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        role = request.form['role']
        
        conn = get_db_connection()
        try:
            conn.execute('INSERT INTO users (username, password, role) VALUES (?, ?, ?)',
                         (username, password, role))
            conn.commit()
            flash("Registration successful! Please login.", "success")
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash("Username already exists!", "danger")
        finally:
            conn.close()
            
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ? AND password = ?', 
                            (username, password)).fetchone()
        conn.close()
        
        if user:
            session['username'] = user['username']
            session['role'] = user['role']
            session['user_id'] = user['id']
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid credentials!", "danger")
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html', username=session['username'], role=session['role'])

# --- FEATURE 1: AI DOUBT CHATBOT ---

@app.route('/chatbot', methods=['GET', 'POST'])
def chatbot():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    response_text = ""
    if request.method == 'POST':
        query = request.form.get('query')
        if query:
            try:
                response = client.models.generate_content(
                    model='gemini-3.5-flash',
                    contents=f"You are a smart campus AI academic assistant. Answer this query concisely: {query}"
                )
                response_text = response.text
            except Exception as e:
                response_text = f"Error reaching AI Service: {str(e)}"
                
    return render_template('chatbot.html', response=response_text)

# --- FEATURE 2: AI NOTES GENERATOR (TEXT & PDF) ---

@app.route('/notes', methods=['GET', 'POST'])
def notes():
    if 'username' not in session:
        return redirect(url_for('login'))
    
    summary = ""
    if request.method == 'POST':
        transcript = request.form.get('transcript', '')
        
        if 'pdf_file' in request.files:
            file = request.files['pdf_file']
            if file and file.filename != '' and file.filename.endswith('.pdf'):
                try:
                    reader = PdfReader(file)
                    extracted_text = ""
                    for page in reader.pages[:15]:
                        text = page.extract_text()
                        if text:
                            extracted_text += "\n" + text
                    if extracted_text.strip():
                        transcript += "\n" + extracted_text
                except Exception as e:
                    summary = f"Error reading PDF file: {str(e)}"

        if transcript.strip() and not summary:
            try:
                response = client.models.generate_content(
                    model='gemini-3.5-flash',
                    contents=f"Summarize the following lecture transcript into clear, structured bullet points quickly:\n\n{transcript}"
                )
                summary = response.text
            except Exception as e:
                summary = f"Error generating notes: {str(e)}"
        elif not transcript.strip() and not summary:
            summary = "The uploaded PDF is empty or text could not be read."
                
    return render_template('notes.html', summary=summary)

# --- FEATURE 3: SMART FACE ATTENDANCE (PURE OPENCV) ---

@app.route('/attendance', methods=['GET', 'POST'])
def attendance():
    if 'username' not in session:
        return redirect(url_for('login'))
        
    conn = get_db_connection()
    message = ""
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
    
    if request.method == 'POST':
        action = request.form.get('action')
        
        if action == 'register_face':
            cap = cv2.VideoCapture(0)
            ret, frame = cap.read()
            cap.release()
            
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
                
                if len(faces) > 0:
                    (x, y, w, h) = faces[0]
                    face_roi = gray[y:y+h, x:x+w]
                    face_roi = cv2.resize(face_roi, (100, 100))
                    
                    _, buffer = cv2.imencode('.jpg', face_roi)
                    encoding_bytes = buffer.tobytes()
                    
                    conn.execute('UPDATE users SET face_encoding = ? WHERE id = ?', 
                                   (encoding_bytes, session['user_id']))
                    conn.commit()
                    message = "Face profile registered successfully via OpenCV!"
                else:
                    message = "No face detected. Please look directly at the camera."
            else:
                message = "Unable to access camera."

        elif action == 'mark_attendance':
            user = conn.execute('SELECT face_encoding FROM users WHERE id = ?', (session['user_id'],)).fetchone()
            
            if not user or not user['face_encoding']:
                message = "Please register your face profile first!"
            else:
                nparr = np.frombuffer(user['face_encoding'], np.uint8)
                saved_face = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
                
                cap = cv2.VideoCapture(0)
                ret, frame = cap.read()
                cap.release()
                
                if ret:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
                    
                    if len(faces) > 0:
                        (x, y, w, h) = faces[0]
                        live_face = gray[y:y+h, x:x+w]
                        live_face = cv2.resize(live_face, (100, 100))
                        
                        err = np.sum((saved_face.astype("float") - live_face.astype("float")) ** 2)
                        err /= float(saved_face.shape[0] * saved_face.shape[1])
                        
                        if err < 4000: 
                            conn.execute('INSERT INTO attendance (username) VALUES (?)', (session['username'],))
                            conn.commit()
                            message = f"Attendance marked for {session['username']}!"
                        else:
                            message = "Face verification failed! Access denied."
                    else:
                        message = "No face detected in live stream."
                else:
                    message = "Unable to access camera."
                
    records = conn.execute('SELECT * FROM attendance WHERE username = ? ORDER BY date DESC', (session['username'],)).fetchall()
    conn.close()
    return render_template('attendance.html', message=message, records=records)
# --- ADMIN ATTENDANCE ---

# --- ADMIN ATTENDANCE DASHBOARD ---

@app.route('/admin/attendance')
def admin_attendance():

    if 'username' not in session:
        return redirect(url_for('login'))

    # Only admin
    if session.get('role') != 'admin':
        flash("Access Denied: Admin only!", "danger")
        return redirect(url_for('dashboard'))

    conn = get_db_connection()

    # Search student
    search = request.args.get('search', '').strip()

    # Date filter
    selected_date = request.args.get('date', '').strip()

    # Base query
    query = '''
        SELECT id, username, date
        FROM attendance
        WHERE 1=1
    '''

    params = []

    # Search by username
    if search:
        query += ' AND username LIKE ?'
        params.append('%' + search + '%')

    # Filter by date
    if selected_date:
        query += ' AND DATE(date) = ?'
        params.append(selected_date)

    query += ' ORDER BY date DESC'

    records = conn.execute(query, params).fetchall()

    # Total unique students
    total_students = conn.execute('''
        SELECT COUNT(*)
        FROM users
        WHERE role = 'student'
    ''').fetchone()[0]

    # Total attendance records
    total_records = conn.execute('''
        SELECT COUNT(*)
        FROM attendance
    ''').fetchone()[0]

    # Today's attendance
    today_present = conn.execute('''
        SELECT COUNT(*)
        FROM attendance
        WHERE DATE(date) = DATE('now', 'localtime')
    ''').fetchone()[0]

    # Unique students present today
    present_students_today = conn.execute('''
        SELECT COUNT(DISTINCT username)
        FROM attendance
        WHERE DATE(date) = DATE('now', 'localtime')
    ''').fetchone()[0]

    # Average attendance per student
    if total_students > 0:

        average_attendance = round(
            (total_records / total_students) * 100,
            2
        )

    else:

        average_attendance = 0

    # Student-wise attendance
    student_stats = conn.execute('''
        SELECT
            u.username,
            COUNT(a.id) AS present_count
        FROM users u
        LEFT JOIN attendance a
            ON u.username = a.username
        WHERE u.role = 'student'
        GROUP BY u.username
        ORDER BY present_count DESC
    ''').fetchall()

    conn.close()

    return render_template(
        'admin_attendance.html',
        records=records,
        total_students=total_students,
        total_records=total_records,
        today_present=present_students_today,
        average_attendance=average_attendance,
        student_stats=student_stats,
        search=search,
        selected_date=selected_date
    )

# --- FEATURE 4: SMART NOTICE BOARD & SUMMARIZER ---

@app.route('/notices', methods=['GET', 'POST'])
def notices():
    if 'username' not in session:
        return redirect(url_for('login'))
        
    conn = get_db_connection()
    summary = ""
    
    if request.method == 'POST':
        action = request.form.get('action')
        
        if action == 'publish_notice':
            if session.get('role') == 'admin':
                title = request.form.get('title')
                content = request.form.get('content')
                if title and content:
                    conn.execute('INSERT INTO notices (title, content, posted_by) VALUES (?, ?, ?)',
                                 (title, content, session['username']))
                    conn.commit()
                    flash("Notice published successfully!", "success")
                else:
                    flash("Title and content cannot be empty!", "warning")
            else:
                flash("Access Denied: Only admins can publish notices.", "danger")
                
        elif action == 'summarize_notice':
            notice_text = request.form.get('notice', '')
            if notice_text.strip():
                try:
                    response = client.models.generate_content(
                        model='gemini-3.5-flash',
                        contents=f"Summarize the following college notice into clear, structured points:\n\n{notice_text}"
                    )
                    summary = response.text
                except Exception as e:
                    summary = f"Error generating summary: {str(e)}"
            else:
                summary = "Please paste some notice text to summarize."
                
    all_notices = conn.execute('SELECT * FROM notices ORDER BY date DESC').fetchall()
    conn.close()
    return render_template('notices.html', notices=all_notices, summary=summary)

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)