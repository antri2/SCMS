from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from datetime import datetime
from functools import wraps
import os
import sys

app = Flask(__name__)
app.secret_key = 'scms_super_secret_key_2024'

# ══════════════════════════════════════════════
#  MYSQL CONFIGURATION  ← edit only these
# ══════════════════════════════════════════════
DB_USER     = 'root'
DB_PASSWORD = 'root'   # ← CHANGE THIS to your MySQL password
DB_HOST     = 'localhost'
DB_PORT     = '3306'
DB_NAME     = 'scms_db'

# ── Validate password is set ─────────────────
if DB_PASSWORD in ('your_password', '', None):
    print("\n" + "="*60)
    print("  ❌  ERROR: MySQL password not set!")
    print("  Open app.py and change DB_PASSWORD on line 16")
    print("  Example:  DB_PASSWORD = 'root123'")
    print("="*60 + "\n")
    sys.exit(1)

app.config['SQLALCHEMY_DATABASE_URI'] = (
    f'mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}'
    '?charset=utf8mb4'
)
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = os.path.join('static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp', 'tiff', 'tif', 'heic', 'heif', 'jfif', 'svg'}
db = SQLAlchemy(app)


# ══════════════════════════════════════════════
#  MODELS
# ══════════════════════════════════════════════

class Organization(db.Model):
    id          = db.Column(db.Integer, primary_key=True)
    name        = db.Column(db.String(150), nullable=False)
    type        = db.Column(db.String(50),  nullable=False)
    description = db.Column(db.Text)
    email       = db.Column(db.String(120), unique=True, nullable=False)
    phone       = db.Column(db.String(20))
    address     = db.Column(db.Text)
    is_verified = db.Column(db.Boolean, default=False)
    created_at  = db.Column(db.DateTime, default=datetime.utcnow)
    complaints  = db.relationship('Complaint', backref='organization', lazy=True)


class User(db.Model):
    id          = db.Column(db.Integer, primary_key=True)
    name        = db.Column(db.String(100), nullable=False)
    email       = db.Column(db.String(120), unique=True, nullable=False)
    password    = db.Column(db.String(200), nullable=False)
    role        = db.Column(db.String(20),  nullable=False)
    org_id      = db.Column(db.Integer, db.ForeignKey('organization.id'), nullable=True)
    is_active   = db.Column(db.Boolean, default=True)
    profile_pic = db.Column(db.String(200), nullable=True)
    created_at  = db.Column(db.DateTime, default=datetime.utcnow)
    org         = db.relationship('Organization', foreign_keys=[org_id])


class Complaint(db.Model):
    id             = db.Column(db.Integer, primary_key=True)
    title          = db.Column(db.String(200), nullable=False)
    description    = db.Column(db.Text,        nullable=False)
    category       = db.Column(db.String(100))
    sentiment      = db.Column(db.String(50))
    priority       = db.Column(db.String(20))
    priority_score = db.Column(db.Float, default=0.0)
    status         = db.Column(db.String(30), default='Pending')
    image_path     = db.Column(db.String(200))
    image_category = db.Column(db.String(100))
    user_id        = db.Column(db.Integer, db.ForeignKey('user.id'),         nullable=False)
    org_id         = db.Column(db.Integer, db.ForeignKey('organization.id'), nullable=False)
    response       = db.Column(db.Text)
    responded_by   = db.Column(db.Integer, db.ForeignKey('user.id'),         nullable=True)
    created_at     = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at     = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    user           = db.relationship('User', foreign_keys=[user_id], backref='complaints')
    responder      = db.relationship('User', foreign_keys=[responded_by])


# ══════════════════════════════════════════════
#  HELPERS / DECORATORS
# ══════════════════════════════════════════════

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please login first.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated


def role_required(*roles):
    def decorator(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            if 'user_id' not in session:
                flash('Please login first.', 'warning')
                return redirect(url_for('login'))
            if session.get('role') not in roles:
                flash('Access denied.', 'danger')
                return redirect(url_for('dashboard'))
            return f(*args, **kwargs)
        return decorated
    return decorator


# ══════════════════════════════════════════════
#  AUTH ROUTES
# ══════════════════════════════════════════════

@app.route('/')
def index():
    orgs  = Organization.query.filter_by(is_verified=True).all()
    stats = {
        'total_complaints': Complaint.query.count(),
        'resolved':         Complaint.query.filter_by(status='Resolved').count(),
        'organizations':    Organization.query.filter_by(is_verified=True).count(),
        'users':            User.query.filter_by(role='user').count()
    }
    return render_template('index.html', orgs=orgs, stats=stats)


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email    = request.form['email']
        password = request.form['password']
        user     = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password) and user.is_active:
            session['user_id']    = user.id
            session['name']       = user.name
            session['role']       = user.role
            session['org_id']     = user.org_id
            session['profile_pic'] = user.profile_pic
            flash(f'Welcome back, {user.name}!', 'success')
            return redirect(url_for('dashboard'))
        flash('Invalid email or password.', 'danger')
    return render_template('auth/login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name     = request.form.get('name', '').strip()
        email    = request.form.get('email', '').strip()
        password = request.form.get('password', '')
        role     = request.form.get('role', 'user')

        # ── Validation ───────────────────────────────────
        if not name or not email or not password:
            flash('All fields are required.', 'danger')
            return redirect(url_for('register'))

        if User.query.filter_by(email=email).first():
            flash('Email already registered. Please login.', 'danger')
            return redirect(url_for('register'))

        try:
            org_id = None

            if role in ['org', 'govt', 'company']:
                org_email = request.form.get('org_email', email).strip()
                # Check org email not already taken
                if Organization.query.filter_by(email=org_email).first():
                    flash('Organisation email already registered.', 'danger')
                    return redirect(url_for('register'))

                org = Organization(
                    name        = request.form.get('org_name', name).strip(),
                    type        = role,
                    description = request.form.get('description', ''),
                    email       = org_email,
                    phone       = request.form.get('phone', ''),
                    address     = request.form.get('address', ''),
                    is_verified = True
                )
                db.session.add(org)
                db.session.flush()   # get org.id before commit
                org_id = org.id

            user = User(
                name     = name,
                email    = email,
                password = generate_password_hash(password),
                role     = role,
                org_id   = org_id
            )
            db.session.add(user)
            db.session.commit()

            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))

        except Exception as e:
            db.session.rollback()
            print(f"[REGISTER ERROR] {e}")
            flash(f'Registration failed: {str(e)}', 'danger')
            return redirect(url_for('register'))

    return render_template('auth/register.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out successfully.', 'info')
    return redirect(url_for('index'))


# ══════════════════════════════════════════════
#  DASHBOARD ROUTER
# ══════════════════════════════════════════════

@app.route('/dashboard')
@login_required
def dashboard():
    role = session.get('role')
    if role == 'superadmin':
        return redirect(url_for('admin_dashboard'))
    elif role in ['org', 'govt', 'company']:
        return redirect(url_for('org_dashboard'))
    else:
        return redirect(url_for('user_dashboard'))


# ══════════════════════════════════════════════
#  USER ROUTES
# ══════════════════════════════════════════════

@app.route('/user/dashboard')
@login_required
def user_dashboard():
    complaints = Complaint.query.filter_by(user_id=session['user_id']).order_by(Complaint.created_at.desc()).all()
    orgs = Organization.query.filter_by(is_verified=True).all()
    stats = {
        'total':       len(complaints),
        'pending':     sum(1 for c in complaints if c.status == 'Pending'),
        'in_progress': sum(1 for c in complaints if c.status == 'In Progress'),
        'resolved':    sum(1 for c in complaints if c.status == 'Resolved')
    }
    return render_template('user/dashboard.html', complaints=complaints, orgs=orgs, stats=stats)


@app.route('/user/complaint/new', methods=['GET', 'POST'])
@login_required
def new_complaint():
    from nlp.classifier import classify_complaint, analyze_sentiment, score_priority
    from nlp.image_classifier import classify_image

    orgs = Organization.query.filter_by(is_verified=True).all()

    if request.method == 'POST':
        title       = request.form['title']
        description = request.form['description']
        org_id      = request.form['org_id']

        category       = classify_complaint(title + ' ' + description)
        sentiment      = analyze_sentiment(description)
        priority_score, priority = score_priority(description, sentiment)

        image_path     = None
        image_category = None

        if 'image' in request.files:
            file = request.files['image']
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filename = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{filename}"
                save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(save_path)
                image_path     = filename
                image_category = classify_image(save_path)
                if image_category and image_category != 'unknown':
                    category = image_category

        try:
            complaint = Complaint(
                title=title, description=description, category=category,
                sentiment=sentiment, priority=priority, priority_score=priority_score,
                image_path=image_path, image_category=image_category,
                user_id=session['user_id'], org_id=int(org_id)
            )
            db.session.add(complaint)
            db.session.commit()
            flash('Complaint submitted successfully!', 'success')
            return redirect(url_for('user_dashboard'))
        except Exception as e:
            db.session.rollback()
            flash(f'Failed to submit complaint: {str(e)}', 'danger')

    return render_template('user/new_complaint.html', orgs=orgs)


@app.route('/user/complaint/<int:cid>')
@login_required
def view_complaint(cid):
    complaint = Complaint.query.get_or_404(cid)
    if session.get('role') == 'user' and complaint.user_id != session['user_id']:
        flash('Access denied.', 'danger')
        return redirect(url_for('user_dashboard'))
    return render_template('user/view_complaint.html', complaint=complaint)


# ══════════════════════════════════════════════
#  ORG / GOVT / COMPANY ROUTES
# ══════════════════════════════════════════════

@app.route('/org/dashboard')
@role_required('org', 'govt', 'company')
def org_dashboard():
    org_id     = session.get('org_id')
    org        = Organization.query.get(org_id)
    complaints = Complaint.query.filter_by(org_id=org_id).order_by(Complaint.created_at.desc()).all()
    stats = {
        'total':       len(complaints),
        'pending':     sum(1 for c in complaints if c.status == 'Pending'),
        'in_progress': sum(1 for c in complaints if c.status == 'In Progress'),
        'resolved':    sum(1 for c in complaints if c.status == 'Resolved'),
        'critical':    sum(1 for c in complaints if c.priority == 'Critical')
    }
    categories = {}
    for c in complaints:
        categories[c.category] = categories.get(c.category, 0) + 1
    return render_template('org/dashboard.html', org=org, complaints=complaints, stats=stats, categories=categories)


@app.route('/org/complaint/<int:cid>', methods=['GET', 'POST'])
@role_required('org', 'govt', 'company')
def org_view_complaint(cid):
    complaint = Complaint.query.get_or_404(cid)
    if complaint.org_id != session.get('org_id'):
        flash('Access denied.', 'danger')
        return redirect(url_for('org_dashboard'))

    if request.method == 'POST':
        complaint.status       = request.form['status']
        complaint.response     = request.form['response']
        complaint.responded_by = session['user_id']
        complaint.updated_at   = datetime.utcnow()
        db.session.commit()
        flash('Complaint updated!', 'success')
        return redirect(url_for('org_dashboard'))

    return render_template('org/view_complaint.html', complaint=complaint)


@app.route('/org/analytics')
@role_required('org', 'govt', 'company')
def org_analytics():
    org_id     = session.get('org_id')
    complaints = Complaint.query.filter_by(org_id=org_id).all()
    data = {'by_category': {}, 'by_priority': {}, 'by_sentiment': {}, 'by_status': {}}
    for c in complaints:
        data['by_category'][c.category]   = data['by_category'].get(c.category, 0) + 1
        data['by_priority'][c.priority]   = data['by_priority'].get(c.priority, 0) + 1
        data['by_sentiment'][c.sentiment] = data['by_sentiment'].get(c.sentiment, 0) + 1
        data['by_status'][c.status]       = data['by_status'].get(c.status, 0) + 1
    return render_template('org/analytics.html', data=data, total=len(complaints))


# ══════════════════════════════════════════════
#  SUPER ADMIN ROUTES
# ══════════════════════════════════════════════

@app.route('/admin/dashboard')
@role_required('superadmin')
def admin_dashboard():
    users      = User.query.order_by(User.created_at.desc()).all()
    orgs       = Organization.query.order_by(Organization.created_at.desc()).all()
    complaints = Complaint.query.order_by(Complaint.created_at.desc()).all()
    stats = {
        'total_users':      User.query.count(),
        'total_orgs':       Organization.query.count(),
        'pending_orgs':     Organization.query.filter_by(is_verified=False).count(),
        'total_complaints': Complaint.query.count(),
        'pending':          Complaint.query.filter_by(status='Pending').count(),
        'resolved':         Complaint.query.filter_by(status='Resolved').count(),
        'critical':         Complaint.query.filter_by(priority='Critical').count()
    }
    return render_template('admin/dashboard.html', users=users, orgs=orgs, complaints=complaints, stats=stats)


@app.route('/admin/org/verify/<int:oid>', methods=['POST'])
@role_required('superadmin')
def verify_org(oid):
    org = Organization.query.get_or_404(oid)
    org.is_verified = True
    db.session.commit()
    flash(f'"{org.name}" has been verified!', 'success')
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/org/reject/<int:oid>', methods=['POST'])
@role_required('superadmin')
def reject_org(oid):
    org = Organization.query.get_or_404(oid)
    db.session.delete(org)
    db.session.commit()
    flash('Organization rejected and removed.', 'warning')
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/user/toggle/<int:uid>', methods=['POST'])
@role_required('superadmin')
def toggle_user(uid):
    user = User.query.get_or_404(uid)
    user.is_active = not user.is_active
    db.session.commit()
    status = 'activated' if user.is_active else 'deactivated'
    flash(f'User {user.name} has been {status}.', 'info')
    return redirect(url_for('admin_dashboard'))


@app.route('/admin/org/add', methods=['GET', 'POST'])
@role_required('superadmin')
def admin_add_org():
    if request.method == 'POST':
        name  = request.form.get('name', '').strip()
        otype = request.form.get('type', 'org')
        email = request.form.get('email', '').strip()
        if not name or not email:
            flash('Name and email are required.', 'danger')
            return redirect(url_for('admin_add_org'))
        if Organization.query.filter_by(email=email).first():
            flash('An organisation with that email already exists.', 'danger')
            return redirect(url_for('admin_add_org'))
        org = Organization(
            name=name, type=otype, email=email,
            phone=request.form.get('phone', ''),
            address=request.form.get('address', ''),
            description=request.form.get('description', ''),
            is_verified=True
        )
        db.session.add(org)
        db.session.commit()
        flash(f'Organisation "{name}" added successfully!', 'success')
        return redirect(url_for('admin_manage_orgs'))
    return render_template('admin/add_org.html')


@app.route('/admin/org/delete/<int:oid>', methods=['POST'])
@role_required('superadmin')
def admin_delete_org(oid):
    org = Organization.query.get_or_404(oid)
    Complaint.query.filter_by(org_id=oid).delete()
    User.query.filter_by(org_id=oid).delete()
    db.session.delete(org)
    db.session.commit()
    flash(f'Organisation "{org.name}" and all related data deleted.', 'warning')
    return redirect(url_for('admin_manage_orgs'))


@app.route('/admin/org/toggle-verify/<int:oid>', methods=['POST'])
@role_required('superadmin')
def admin_toggle_verify(oid):
    org = Organization.query.get_or_404(oid)
    org.is_verified = not org.is_verified
    db.session.commit()
    status = 'verified' if org.is_verified else 'unverified'
    flash(f'"{org.name}" is now {status}.', 'info')
    return redirect(url_for('admin_manage_orgs'))


@app.route('/admin/orgs')
@role_required('superadmin')
def admin_manage_orgs():
    orgs = Organization.query.order_by(Organization.created_at.desc()).all()
    for org in orgs:
        org.complaint_count = Complaint.query.filter_by(org_id=org.id).count()
    return render_template('admin/manage_orgs.html', orgs=orgs)


@app.route('/admin/analytics')
@role_required('superadmin')
def admin_analytics():
    complaints = Complaint.query.all()
    orgs       = Organization.query.filter_by(is_verified=True).all()
    data = {'by_category': {}, 'by_priority': {}, 'by_sentiment': {}, 'by_status': {}, 'by_org': {}}
    for c in complaints:
        data['by_category'][c.category or 'Unknown']   = data['by_category'].get(c.category or 'Unknown', 0) + 1
        data['by_priority'][c.priority or 'Unknown']   = data['by_priority'].get(c.priority or 'Unknown', 0) + 1
        data['by_sentiment'][c.sentiment or 'Unknown'] = data['by_sentiment'].get(c.sentiment or 'Unknown', 0) + 1
        data['by_status'][c.status]                    = data['by_status'].get(c.status, 0) + 1
        org_name = c.organization.name if c.organization else 'Unknown'
        data['by_org'][org_name] = data['by_org'].get(org_name, 0) + 1
    return render_template('admin/analytics.html', data=data, total=len(complaints), orgs=orgs)


# ══════════════════════════════════════════════
#  API ENDPOINTS
# ══════════════════════════════════════════════

@app.route('/api/stats')
def api_stats():
    return jsonify({
        'total':       Complaint.query.count(),
        'pending':     Complaint.query.filter_by(status='Pending').count(),
        'in_progress': Complaint.query.filter_by(status='In Progress').count(),
        'resolved':    Complaint.query.filter_by(status='Resolved').count(),
        'critical':    Complaint.query.filter_by(priority='Critical').count()
    })


@app.route('/api/orgs')
def api_orgs():
    orgs = Organization.query.filter_by(is_verified=True).all()
    return jsonify([{'id': o.id, 'name': o.name, 'type': o.type} for o in orgs])


@app.route('/api/orgs/search')
def api_orgs_search():
    q    = request.args.get('q', '').strip().lower()
    orgs = Organization.query.filter_by(is_verified=True).all()
    if q:
        orgs = [o for o in orgs if q in o.name.lower() or q in o.type.lower()
                or (o.description and q in o.description.lower())]
    return jsonify([{
        'id': o.id, 'name': o.name, 'type': o.type,
        'email': o.email, 'description': (o.description or '')[:80]
    } for o in orgs[:20]])


# ══════════════════════════════════════════════
#  PROFILE
# ══════════════════════════════════════════════

@app.route('/profile', methods=['GET', 'POST'])
@login_required
def profile():
    user = User.query.get_or_404(session['user_id'])
    if request.method == 'POST':
        if 'profile_pic' in request.files:
            file = request.files['profile_pic']
            if file and file.filename and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filename = f"profile_{user.id}_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{filename}"
                file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
                if user.profile_pic:
                    old = os.path.join(app.config['UPLOAD_FOLDER'], user.profile_pic)
                    if os.path.exists(old):
                        os.remove(old)
                user.profile_pic = filename
                session['profile_pic'] = filename
        new_name = request.form.get('name', '').strip()
        if new_name and new_name != user.name:
            user.name = new_name
            session['name'] = new_name
        db.session.commit()
        flash('Profile updated successfully!', 'success')
        return redirect(url_for('profile'))
    return render_template('user/profile.html', user=user)


@app.route('/profile/remove-pic', methods=['POST'])
@login_required
def remove_profile_pic():
    user = User.query.get_or_404(session['user_id'])
    if user.profile_pic:
        old = os.path.join(app.config['UPLOAD_FOLDER'], user.profile_pic)
        if os.path.exists(old):
            os.remove(old)
        user.profile_pic = None
        session.pop('profile_pic', None)
        db.session.commit()
        flash('Profile picture removed.', 'info')
    return redirect(url_for('profile'))


# ══════════════════════════════════════════════
#  HELP PAGES
# ══════════════════════════════════════════════

@app.route('/help/how-to-file')
def how_to_file():
    return render_template('help/how_to_file.html')

@app.route('/help/contact-support')
def contact_support():
    return render_template('help/contact_support.html')

@app.route('/help/user-guide')
def user_guide():
    return render_template('help/user_guide.html')


# ══════════════════════════════════════════════
#  INIT DB + SEED SUPERADMIN
# ══════════════════════════════════════════════

def seed_superadmin():
    if not User.query.filter_by(role='superadmin').first():
        admin = User(
            name='Super Admin',
            email='admin@scms.com',
            password=generate_password_hash('admin123'),
            role='superadmin'
        )
        db.session.add(admin)
        db.session.commit()
        print('✅  Superadmin created — email: admin@scms.com | password: admin123')
    else:
        print('✅  Superadmin already exists.')


if __name__ == '__main__':
    with app.app_context():
        try:
            db.create_all()
            print('✅  Database tables created.')
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            seed_superadmin()
        except Exception as e:
            print(f'\n❌  Database error: {e}')
            print('    Check DB_PASSWORD in app.py and make sure MySQL is running.\n')
            sys.exit(1)
    app.run(debug=True)
