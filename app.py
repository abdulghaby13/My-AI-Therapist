from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin, login_user, LoginManager, login_required, logout_user, current_user
import os
import datetime

# ✅ تم التعديل: استيراد الدالة باسمها الأصلي
from chatbot_model import analyze_sentiment, generate_response

# ⚙ تهيئة التطبيق
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SECRET_KEY'] = 'your_super_secret_key'  # ⚠️ قم بتغيير هذا المفتاح إلى قيمة قوية
db = SQLAlchemy(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message_category = "info"


# --- نماذج قاعدة البيانات (Database Models) ---
class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(20), unique=True, nullable=False)
    password = db.Column(db.String(80), nullable=False) # ⚠️ في تطبيق حقيقي يجب استخدام التشفير
    chats = db.relationship('ChatSession', backref='user', lazy=True)

class ChatSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(100), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.datetime.now)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    messages = db.relationship('Message', backref='session', lazy=True)

class Message(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    sender = db.Column(db.String(10), nullable=False)  # 'user' or 'model'
    text = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.datetime.now)
    session_id = db.Column(db.Integer, db.ForeignKey('chat_session.id'), nullable=False)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


# --- نقاط النهاية (API Endpoints) ---

@app.route("/")
@login_required
def home():
    """Serves the main chatbot page (index.html)."""
    return render_template("index.html")

@app.route("/login", methods=['GET', 'POST'])
def login():
    """Handles user login."""
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and user.password == password:
            login_user(user)
            flash('تم تسجيل الدخول بنجاح!', 'success')
            return redirect(url_for('home'))
        flash('اسم المستخدم أو كلمة المرور غير صحيحة.', 'error')
    return render_template("login.html")

@app.route("/register", methods=['GET', 'POST'])
def register():
    """Handles new user registration."""
    if current_user.is_authenticated:
        return redirect(url_for('home'))
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        existing_user = User.query.filter_by(username=username).first()
        if existing_user:
            flash('اسم المستخدم موجود بالفعل. اختر اسمًا آخر.', 'error')
            return redirect(url_for('register'))
        
        new_user = User(username=username, password=password)
        db.session.add(new_user)
        db.session.commit()
        login_user(new_user)
        flash('تم إنشاء الحساب بنجاح!', 'success')
        return redirect(url_for('home'))
    return render_template("register.html")

@app.route("/logout")
@login_required
def logout():
    """Logs out the current user."""
    logout_user()
    flash('تم تسجيل الخروج.', 'info')
    return redirect(url_for('login'))

@app.route("/chat", methods=["POST"])
@login_required
def chat():
    """API endpoint to receive user messages and generate responses."""
    data = request.get_json()
    message = data.get("message", "").strip()
    session_id = data.get("session_id")
    selected_language = data.get("language", "ar")
    
    if not message:
        return jsonify({"reply": "من فضلك اكتب رسالة 😅" if selected_language == "ar" else "Please type a message! 😅"})

    if session_id is None:
        new_session = ChatSession(title="New Chat" if selected_language == "en" else "محادثة جديدة", user_id=current_user.id)
        db.session.add(new_session)
        db.session.commit()
        session_id = new_session.id
    
    chat_history = []
    current_session = ChatSession.query.get(session_id)
    if current_session:
        for msg in current_session.messages:
            chat_history.append({"role": msg.sender, "parts": [{"text": msg.text}]})
    
    # ✅ تم التعديل: استقبال الرد والشعور
    reply, sentiment = generate_response(message, chat_history, selected_language)

    user_msg = Message(sender='user', text=message, session_id=session_id)
    bot_msg = Message(sender='model', text=reply, session_id=session_id) # استخدام 'reply' هنا
    db.session.add_all([user_msg, bot_msg])
    db.session.commit()

    # ✅ تم التعديل: إرجاع الرد والشعور
    return jsonify({"reply": reply, "sentiment": sentiment, "session_id": session_id})

@app.route("/get_chats")
@login_required
def get_chats():
    """Retrieves all chat sessions for the current user."""
    sessions = ChatSession.query.filter_by(user_id=current_user.id).order_by(ChatSession.created_at.desc()).all()
    chats_list = []
    for s in sessions:
        first_message = s.messages[0].text[:50] if s.messages else "محادثة فارغة"
        chats_list.append({
            "id": s.id,
            "title": first_message + "..." if len(first_message) == 50 else first_message,
            "created_at": s.created_at.strftime("%Y-%m-%d %H:%M")
        })
    return jsonify({"chats": chats_list})

@app.route("/get_session/<int:session_id>")
@login_required
def get_session(session_id):
    """Retrieves messages for a specific chat session."""
    session_data = ChatSession.query.get_or_404(session_id)
    if session_data.user_id != current_user.id:
        return jsonify({"error": "غير مصرح لك بالوصول إلى هذه الجلسة"}), 403
    
    messages = [{"sender": msg.sender, "text": msg.text} for msg in session_data.messages]
    return jsonify({"messages": messages})

if __name__ == "__main__":
    with app.app_context():
        db.create_all()
    app.run(debug=True)
