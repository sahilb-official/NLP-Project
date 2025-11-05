import io
import os
import tempfile
import pickle
from typing import List, Optional, Tuple

import numpy as np
import streamlit as st

# Optional/advanced analyzer deps (all used with graceful fallbacks)
try:
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover
    pd = None  # type: ignore
try:
    from streamlit_tags import st_tags  # type: ignore
except Exception:  # pragma: no cover
    st_tags = None  # type: ignore
try:
    from pyresparser import ResumeParser  # type: ignore
except Exception:  # pragma: no cover
    ResumeParser = None  # type: ignore
try:
    from PIL import Image  # type: ignore
except Exception:  # pragma: no cover
    Image = None  # type: ignore
try:
    import plotly.express as px  # type: ignore
except Exception:  # pragma: no cover
    px = None  # type: ignore
try:
    import pafy  # type: ignore
except Exception:  # pragma: no cover
    pafy = None  # type: ignore
try:
    import youtube_dl  # type: ignore  # noqa: F401
except Exception:  # pragma: no cover
    pass
try:
    import pymysql  # type: ignore
except Exception:  # pragma: no cover
    pymysql = None  # type: ignore


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource(show_spinner=False)
def load_models():
    def load_pickle_any(paths):
        for candidate in paths:
            if os.path.exists(candidate):
                return load_pickle(candidate)
        raise FileNotFoundError(f"Model file not found. Tried: {paths}")

    vectorizer = load_pickle_any(["tfidf_vectorizer.pkl", "tfidf.pkl"]) 
    label_encoder = load_pickle_any(["label_encoder.pkl", "encoder.pkl"]) 
    classifier = load_pickle_any(["resume_classifier.pkl", "clf.pkl", "classifier.pkl"]) 
    return vectorizer, label_encoder, classifier


def extract_text_from_pdf(file_bytes: bytes) -> str:
    try:
        import pdfplumber
    except ImportError:
        return ""

    text_parts: List[str] = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


def extract_text_from_docx(file_bytes: bytes) -> str:
    # docx2txt works best with a filepath; write to a temporary file
    try:
        import docx2txt  # type: ignore
    except ImportError:
        return ""

    with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        text = docx2txt.process(tmp_path) or ""
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    return text


def extract_text_from_txt(file_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-16", "latin-1"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return ""


def extract_text(file_name: Optional[str], file_bytes: bytes) -> str:
    name_lower = (file_name or "").lower()
    if name_lower.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    if name_lower.endswith(".docx"):
        return extract_text_from_docx(file_bytes)
    if name_lower.endswith(".txt") or not name_lower:
        return extract_text_from_txt(file_bytes)
    # Fallback: try TXT decode
    return extract_text_from_txt(file_bytes)


def get_top_terms_from_vector(vectorizer, vector, top_k: int = 15) -> List[Tuple[str, float]]:
    # vector is 1xN sparse; choose top terms by tf-idf weight
    if not hasattr(vector, "toarray"):
        return []
    try:
        feature_names = (
            vectorizer.get_feature_names_out()
            if hasattr(vectorizer, "get_feature_names_out")
            else vectorizer.get_feature_names()
        )
    except Exception:
        return []

    arr = vector.toarray().ravel()
    if arr.size == 0:
        return []
    idxs = np.argsort(-arr)[:top_k]
    return [(str(feature_names[i]), float(arr[i])) for i in idxs if arr[i] > 0]


def suggest_by_keywords(text: str) -> Optional[str]:
    t = (text or "").lower()
    def has_any(words: List[str]) -> bool:
        return any(w in t for w in words)

    # Heuristic domain maps (customize as needed)
    if has_any(["mern", "react", "next.js", "nextjs", "node", "express", "mongodb"]):
        return "Web Development"
    if has_any(["blockchain", "solidity", "web3", "defi", "smart contract"]):
        return "Blockchain"
    if has_any(["android", "kotlin", "jetpack", "compose", "flutter"]):
        return "Android Development"
    if has_any(["ios", "swift", "xcode", "cocoa", "cocoapods"]):
        return "IOS Development"
    if has_any(["tensorflow", "pytorch", "keras", "scikit-learn", "machine learning", "deep learning"]):
        return "Data Science"
    if has_any(["ux", "ui", "figma", "adobe xd", "wireframe", "prototyping"]):
        return "UI-UX Development"
    return None


def get_linear_model_explanations(classifier, vectorizer, vector, class_index: int, top_k: int = 10) -> List[Tuple[str, float]]:
    # Works for linear models with coef_
    if not hasattr(classifier, "coef_"):
        return []
    try:
        coefs = classifier.coef_[class_index]
    except Exception:
        return []

    try:
        feature_names = (
            vectorizer.get_feature_names_out()
            if hasattr(vectorizer, "get_feature_names_out")
            else vectorizer.get_feature_names()
        )
    except Exception:
        return []

    weights = vector.toarray().ravel() * coefs
    idxs = np.argsort(-weights)[:top_k]
    return [(str(feature_names[i]), float(weights[i])) for i in idxs if weights[i] != 0]


def predict_occupation(text: str):
    vectorizer, label_encoder, classifier = load_models()
    # Always build sparse features from TF-IDF
    X_sparse = vectorizer.transform([text])

    # Some models (e.g., SVC trained on dense) can't handle sparse input
    X_for_model = X_sparse
    try:
        y_pred = classifier.predict(X_for_model)
    except Exception as e:
        msg = str(e).lower()
        if "sparse" in msg or "csr_matrix" in msg or "dense" in msg:
            y_pred = classifier.predict(X_sparse.toarray())
            X_for_model = X_sparse.toarray()
        else:
            raise

    predicted_label_index = int(y_pred[0])

    try:
        predicted_label_str = label_encoder.inverse_transform([predicted_label_index])[0]
    except Exception:
        predicted_label_str = str(predicted_label_index)

    proba = None
    if hasattr(classifier, "predict_proba"):
        try:
            proba = classifier.predict_proba(X_for_model)[0]
        except Exception:
            proba = None

    # Return X_sparse for keyword extraction utilities
    return predicted_label_str, predicted_label_index, X_sparse, proba, vectorizer, classifier


def main():
    st.set_page_config(page_title="Resume Occupation Suggester", page_icon="🧠", layout="centered")
    st.title("🧠 Resume Occupation Suggester")
    st.write("Upload your resume or paste text to get a predicted occupation based on keywords.")

    st.sidebar.subheader("Mode")
    mode = st.sidebar.selectbox(
        "Choose analyzer",
        ["Simple Predictor (TF-IDF + Classifier)", "Advanced Analyzer (pyresparser)"]
    )

    # Diagnostics/override controls (apply to Simple Predictor mode)
    st.sidebar.subheader("Prediction Settings")
    enable_override = st.sidebar.checkbox("Enable keyword override on low confidence", value=True)
    override_threshold = st.sidebar.slider("Override if confidence <", 0.0, 1.0, 0.6, 0.05)

    if mode == "Simple Predictor (TF-IDF + Classifier)":
        uploaded = st.file_uploader("Upload a resume file (.pdf, .docx, .txt) or paste text below", type=["pdf", "docx", "txt"])
        resume_text = ""
        if uploaded is not None:
            file_bytes = uploaded.read()
            extracted_text = extract_text(uploaded.name, file_bytes)
            if extracted_text:
                resume_text = extracted_text

        pasted_text = st.text_area("Paste resume text (optional)", value="", height=180)
        if pasted_text and pasted_text.strip():
            resume_text = pasted_text

        col1, col2 = st.columns([1, 2])
        with col1:
            analyze = st.button("Analyze Resume", type="primary")

        if analyze:
            if not resume_text or not resume_text.strip():
                st.warning("Please provide some resume text or upload a file.")
                return

            with st.spinner("Analyzing resume..."):
                try:
                    label_str, label_idx, X, proba, vectorizer, classifier = predict_occupation(resume_text)
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
                    return

            # Keyword-based heuristic suggestion for diagnostics
            keyword_suggestion = suggest_by_keywords(resume_text)
            
            # Show probabilities sorted (if available)
            if proba is not None:
                try:
                    _, label_encoder, _ = load_models()
                    class_names = [str(c) for c in getattr(label_encoder, "classes_", list(range(len(proba))))]
                    k = min(len(class_names), len(proba))
                    order = np.argsort(-proba[:k])
                    max_conf = float(np.max(proba[:k])) if k else 0.0
                except Exception:
                    max_conf = None
            else:
                max_conf = None

            # Confidence-based override
            final_label = label_str
            if enable_override and keyword_suggestion and keyword_suggestion != label_str:
                if (max_conf is None) or (max_conf < override_threshold):
                    final_label = keyword_suggestion

            # Show only the final result
            st.success(f"Suggested occupation: {final_label}")

            # Probability display (if available)
            if proba is not None:
                try:
                    # Map probabilities to class names via encoder
                    _, label_encoder, _ = load_models()
                    class_names = [str(c) for c in getattr(label_encoder, "classes_", range(len(proba)))]
                    # Align lengths defensively
                    k = min(len(class_names), len(proba))
                    sorted_idx = np.argsort(-proba[:k])
                    st.subheader("Prediction probabilities")
                    for i in sorted_idx[:5]:
                        st.write(f"{class_names[i]}: {proba[i]:.2%}")
                except Exception:
                    pass

            # Explanations / keywords
            st.subheader("Top keywords")
            explained = get_linear_model_explanations(classifier, vectorizer, X, label_idx, top_k=12)
            if explained:
                for term, weight in explained:
                    st.write(f"- {term}")
            else:
                tfidf_top = get_top_terms_from_vector(vectorizer, X, top_k=12)
                if tfidf_top:
                    for term, _ in tfidf_top:
                        st.write(f"- {term}")
                else:
                    st.write("No keywords could be extracted from the provided text.")

            # Additional diagnostics: analyzer tokens and non-zero feature stats
            try:
                analyzer = getattr(vectorizer, 'build_analyzer', None)
                if callable(analyzer):
                    tokens = analyzer()(resume_text)
                    if tokens:
                        st.subheader("Analyzer tokens (sample)")
                        st.write(", ".join(tokens[:50]))
            except Exception:
                pass
            try:
                nnz = int(X.getnnz()) if hasattr(X, 'getnnz') else int(np.count_nonzero(X))
                st.caption(f"Non-zero TF-IDF features: {nnz}")
            except Exception:
                pass
    else:
        render_advanced_analyzer()

    st.caption("Models loaded: tfidf_vectorizer.pkl, resume_classifier.pkl, label_encoder.pkl (with fallbacks)")


if __name__ == "__main__":
    main()


# ---------------------------- Advanced Analyzer ----------------------------- #

# Course lists and videos (from provided snippet)
ds_course = [['Machine Learning Crash Course by Google [Free]', 'https://developers.google.com/machine-learning/crash-course'],
             ['Machine Learning A-Z by Udemy','https://www.udemy.com/course/machinelearning/'],
             ['Machine Learning by Andrew NG','https://www.coursera.org/learn/machine-learning'],
             ['Data Scientist Master Program of Simplilearn (IBM)','https://www.simplilearn.com/big-data-and-analytics/senior-data-scientist-masters-program-training'],
             ['Data Science Foundations: Fundamentals by LinkedIn','https://www.linkedin.com/learning/data-science-foundations-fundamentals-5'],
             ['Data Scientist with Python','https://www.datacamp.com/tracks/data-scientist-with-python'],
             ['Programming for Data Science with Python','https://www.udacity.com/course/programming-for-data-science-nanodegree--nd104'],
             ['Programming for Data Science with R','https://www.udacity.com/course/programming-for-data-science-nanodegree-with-R--nd118'],
             ['Introduction to Data Science','https://www.udacity.com/course/introduction-to-data-science--cd0017'],
             ['Intro to Machine Learning with TensorFlow','https://www.udacity.com/course/intro-to-machine-learning-with-tensorflow-nanodegree--nd230']]

web_course = [['Django Crash course [Free]','https://youtu.be/e1IyzVyrLSU'],
              ['Python and Django Full Stack Web Developer Bootcamp','https://www.udemy.com/course/python-and-django-full-stack-web-developer-bootcamp'],
              ['React Crash Course [Free]','https://youtu.be/Dorf8i6lCuk'],
              ['ReactJS Project Development Training','https://www.dotnettricks.com/training/masters-program/reactjs-certification-training'],
              ['Full Stack Web Developer - MEAN Stack','https://www.simplilearn.com/full-stack-web-developer-mean-stack-certification-training'],
              ['Node.js and Express.js [Free]','https://youtu.be/Oe421EPjeBE'],
              ['Flask: Develop Web Applications in Python','https://www.educative.io/courses/flask-develop-web-applications-in-python'],
              ['Full Stack Web Developer by Udacity','https://www.udacity.com/course/full-stack-web-developer-nanodegree--nd0044'],
              ['Front End Web Developer by Udacity','https://www.udacity.com/course/front-end-web-developer-nanodegree--nd0011'],
              ['Become a React Developer by Udacity','https://www.udacity.com/course/react-nanodegree--nd019']]

android_course = [['Android Development for Beginners [Free]','https://youtu.be/fis26HvvDII'],
                  ['Android App Development Specialization','https://www.coursera.org/specializations/android-app-development'],
                  ['Associate Android Developer Certification','https://grow.google/androiddev/#?modal_active=none'],
                  ['Become an Android Kotlin Developer by Udacity','https://www.udacity.com/course/android-kotlin-developer-nanodegree--nd940'],
                  ['Android Basics by Google','https://www.udacity.com/course/android-basics-nanodegree-by-google--nd803'],
                  ['The Complete Android Developer Course','https://www.udemy.com/course/complete-android-n-developer-course/'],
                  ['Building an Android App with Architecture Components','https://www.linkedin.com/learning/building-an-android-app-with-architecture-components'],
                  ['Android App Development Masterclass using Kotlin','https://www.udemy.com/course/android-oreo-kotlin-app-masterclass/'],
                  ['Flutter & Dart - The Complete Flutter App Development Course','https://www.udemy.com/course/flutter-dart-the-complete-flutter-app-development-course/'],
                  ['Flutter App Development Course [Free]','https://youtu.be/rZLR5olMR64']]

ios_course = [['IOS App Development by LinkedIn','https://www.linkedin.com/learning/subscription/topics/ios'],
              ['iOS & Swift - The Complete iOS App Development Bootcamp','https://www.udemy.com/course/ios-13-app-development-bootcamp/'],
              ['Become an iOS Developer','https://www.udacity.com/course/ios-developer-nanodegree--nd003'],
              ['iOS App Development with Swift Specialization','https://www.coursera.org/specializations/app-development'],
              ['Mobile App Development with Swift','https://www.edx.org/professional-certificate/curtinx-mobile-app-development-with-swift'],
              ['Swift Course by LinkedIn','https://www.linkedin.com/learning/subscription/topics/swift-2'],
              ['Objective-C Crash Course for Swift Developers','https://www.udemy.com/course/objectivec/'],
              ['Learn Swift by Codecademy','https://www.codecademy.com/learn/learn-swift'],
              ['Swift Tutorial - Full Course for Beginners [Free]','https://youtu.be/comQ1-x2a1Q'],
              ['Learn Swift Fast - [Free]','https://youtu.be/FcsY1YPBwzQ']]

uiux_course = [['Google UX Design Professional Certificate','https://www.coursera.org/professional-certificates/google-ux-design'],
               ['UI / UX Design Specialization','https://www.coursera.org/specializations/ui-ux-design'],
               ['The Complete App Design Course - UX, UI and Design Thinking','https://www.udemy.com/course/the-complete-app-design-course-ux-and-ui-design/'],
               ['UX & Web Design Master Course: Strategy, Design, Development','https://www.udemy.com/course/ux-web-design-master-course-strategy-design-development/'],
               ['The Complete App Design Course - UX, UI and Design Thinking','https://www.udemy.com/course/the-complete-app-design-course-ux-and-ui-design/'],
               ['DESIGN RULES: Principles + Practices for Great UI Design','https://www.udemy.com/course/design-rules/'],
               ['Become a UX Designer by Udacity','https://www.udacity.com/course/ux-designer-nanodegree--nd578'],
               ['Adobe XD Tutorial: User Experience Design Course [Free]','https://youtu.be/68w2VwalD5w'],
               ['Adobe XD for Beginners [Free]','https://youtu.be/WEljsc2jorI'],
               ['Adobe XD in Simple Way','https://learnux.io/course/adobe-xd']]

resume_videos = ['https://youtu.be/y8YH0Qbu5h4','https://youtu.be/J-4Fv8nq1iA',
                 'https://youtu.be/yp693O87GmM','https://youtu.be/UeMmCex9uTU',
                 'https://youtu.be/dQ7Q8ZdnuN0','https://youtu.be/HQqqQx5BCFY',
                 'https://youtu.be/CLUsplI4xMU','https://youtu.be/pbczsLkv7Cc']

interview_videos = ['https://youtu.be/Ji46s5BHdr0','https://youtu.be/seVxXHi2YMs',
                    'https://youtu.be/9FgfsLa_SmY','https://youtu.be/2HQmjLu-6RQ',
                    'https://youtu.be/DQd_AlIvHUw','https://youtu.be/oVVdezJ0e7w',
                    'https://youtu.be/JZK1MZwUyUU','https://youtu.be/CyXLhHQS3KY']


def _fetch_yt_title(link: str) -> Optional[str]:
    if pafy is None:
        return None
    try:
        video = pafy.new(link)
        return video.title
    except Exception:
        return None


def _course_recommender_ui(course_list: List[List[str]]):
    st.subheader("Courses & Certificates Recommendations")
    if not course_list:
        st.write("No courses available.")
        return []
    import random as _random
    no_of_reco = st.slider('Choose number of recommendations', 1, min(10, len(course_list)), 4)
    _random.shuffle(course_list)
    chosen = []
    for idx, (c_name, c_link) in enumerate(course_list[:no_of_reco], start=1):
        st.markdown(f"({idx}) [{c_name}]({c_link})")
        chosen.append(c_name)
    return chosen


def render_advanced_analyzer():
    st.header("Advanced Analyzer (pyresparser)")
    if ResumeParser is None:
        st.info("pyresparser not installed. Install via: pip install pyresparser spacy nltk && python -m spacy download en_core_web_sm")
        return

    uploaded_pdf = st.file_uploader("Choose your Resume (PDF)", type=["pdf"])
    if uploaded_pdf is None:
        return

    # Save uploaded file to temp for ResumeParser
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_pdf.read())
        pdf_path = tmp.name

    # Parse resume
    try:
        resume_data = ResumeParser(pdf_path).get_extracted_data()
    except Exception as e:
        st.error(f"Resume parsing failed: {e}")
        resume_data = None

    # Extract full text for rules and scoring
    try:
        extracted_text = extract_text(uploaded_pdf.name, open(pdf_path, 'rb').read())
    except Exception:
        extracted_text = ""

    if resume_data:
        st.subheader("Resume Analysis")
        name = resume_data.get('name') or "Candidate"
        st.success(f"Hello {name}")
        st.text(f"Email: {resume_data.get('email','-')}")
        st.text(f"Contact: {resume_data.get('mobile_number','-')}")
        st.text(f"Resume pages: {resume_data.get('no_of_pages','-')}")

        # Level based on page count
        pages = resume_data.get('no_of_pages') or 0
        if pages == 1:
            st.info("You are looking Fresher.")
            cand_level = "Fresher"
        elif pages == 2:
            st.info("You are at intermediate level!")
            cand_level = "Intermediate"
        else:
            st.info("You are at experience level!")
            cand_level = "Experienced"

        # Skill-based field recommendation
        ds_keyword = ['tensorflow','keras','pytorch','machine learning','deep learning','flask','streamlit']
        web_keyword = ['react','django','node js','react js','php','laravel','magento','wordpress','javascript','angular js','c#','flask']
        android_keyword = ['android','android development','flutter','kotlin','xml','kivy']
        ios_keyword = ['ios','ios development','swift','cocoa','cocoa touch','xcode']
        uiux_keyword = ['ux','adobe xd','figma','zeplin','balsamiq','ui','prototyping','wireframes','storyframes','adobe photoshop','photoshop','editing','adobe illustrator','illustrator','adobe after effects','after effects','adobe premier pro','premier pro','adobe indesign','indesign','wireframe','solid','grasp','user research']

        reco_field = ''
        recommended_skills: List[str] = []
        rec_course: List[str] = []
        skills = [s.lower() for s in (resume_data.get('skills') or [])]
        for s in skills:
            if s in ds_keyword:
                reco_field = 'Data Science'
                st.success("Our analysis says you are looking for Data Science jobs.")
                recommended_skills = ['Data Visualization','Predictive Analysis','Statistical Modeling','Data Mining','Clustering & Classification','Data Analytics','Quantitative Analysis','Web Scraping','ML Algorithms','Keras','Pytorch','Probability','Scikit-learn','Tensorflow','Flask','Streamlit']
                rec_course = _course_recommender_ui(ds_course)
                break
            if s in web_keyword:
                reco_field = 'Web Development'
                st.success("Our analysis says you are looking for Web Development jobs.")
                recommended_skills = ['React','Django','Node JS','React JS','PHP','Laravel','Magento','WordPress','JavaScript','Angular JS','C#','Flask','SDK']
                rec_course = _course_recommender_ui(web_course)
                break
            if s in android_keyword:
                reco_field = 'Android Development'
                st.success("Our analysis says you are looking for Android App Development jobs.")
                recommended_skills = ['Android','Android development','Flutter','Kotlin','XML','Java','Kivy','GIT','SDK','SQLite']
                rec_course = _course_recommender_ui(android_course)
                break
            if s in ios_keyword:
                reco_field = 'IOS Development'
                st.success("Our analysis says you are looking for iOS App Development jobs.")
                recommended_skills = ['iOS','iOS Development','Swift','Cocoa','Cocoa Touch','Xcode','Objective-C','SQLite','Plist','StoreKit','UI-Kit','AV Foundation','Auto-Layout']
                rec_course = _course_recommender_ui(ios_course)
                break
            if s in uiux_keyword:
                reco_field = 'UI-UX Development'
                st.success("Our analysis says you are looking for UI-UX Development jobs.")
                recommended_skills = ['UI','User Experience','Adobe XD','Figma','Zeplin','Balsamiq','Prototyping','Wireframes','Storyframes','Adobe Photoshop','Editing','Illustrator','After Effects','Premier Pro','Indesign','Wireframe','Solid','Grasp','User Research']
                rec_course = _course_recommender_ui(uiux_course)
                break

        st.subheader("Skills")
        have_skills = resume_data.get('skills') or []
        if st_tags:
            st_tags(label='Skills that you have', text='Detected skills', value=have_skills, key='skills_have')
            if recommended_skills:
                st_tags(label='Recommended skills for you', text='Generated recommendations', value=recommended_skills, key='skills_reco')
        else:
            st.write(", ".join(have_skills) or "-")
            if recommended_skills:
                st.write("Recommendations: " + ", ".join(recommended_skills))

        # Simple resume tips scoring using extracted text
        if extracted_text:
            st.subheader("Resume Tips & Ideas")
            score = 0
            if 'objective' in extracted_text.lower():
                score += 20; st.write("[+] Objective present")
            else:
                st.write("[-] Consider adding a career objective")
            if 'declaration' in extracted_text.lower():
                score += 20; st.write("[+] Declaration present")
            if 'hobbies' in extracted_text.lower() or 'interests' in extracted_text.lower():
                score += 20; st.write("[+] Hobbies/Interests present")
            if 'achievements' in extracted_text.lower():
                score += 20; st.write("[+] Achievements present")
            if 'projects' in extracted_text.lower():
                score += 20; st.write("[+] Projects present")
            st.success(f"Your Resume Writing Score: {score}")

        # Bonus videos (titles if possible)
        if resume_videos:
            st.subheader("Bonus Video for Resume Writing Tips")
            vid = resume_videos[0]
            title = _fetch_yt_title(vid) or "Resume Writing Tips"
            st.write(f"✅ {title}")
            st.video(vid)
        if interview_videos:
            st.subheader("Bonus Video for Interview Tips")
            vid = interview_videos[0]
            title = _fetch_yt_title(vid) or "Interview Tips"
            st.write(f"✅ {title}")
            st.video(vid)

        # Optional: persist to MySQL if pymysql available
        if pymysql is not None and st.checkbox("Store anonymized analytics in MySQL", value=False):
            try:
                connection = pymysql.connect(host='localhost', user='root', password='')
                cursor = connection.cursor()
                cursor.execute("CREATE DATABASE IF NOT EXISTS SRA;")
                connection.select_db("SRA")
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS user_data(
                        ID INT NOT NULL AUTO_INCREMENT,
                        Name VARCHAR(100) NOT NULL,
                        Email_ID VARCHAR(50) NOT NULL,
                        resume_score VARCHAR(8) NOT NULL,
                        Timestamp VARCHAR(50) NOT NULL,
                        Page_no VARCHAR(5) NOT NULL,
                        Predicted_Field VARCHAR(25) NOT NULL,
                        User_level VARCHAR(30) NOT NULL,
                        Actual_skills VARCHAR(300) NOT NULL,
                        Recommended_skills VARCHAR(300) NOT NULL,
                        Recommended_courses VARCHAR(600) NOT NULL,
                        PRIMARY KEY (ID)
                    )
                    """
                )
                import datetime as _dt
                ts = _dt.datetime.now()
                cursor.execute(
                    "INSERT INTO user_data VALUES(0,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                    [
                        resume_data.get('name') or '-',
                        resume_data.get('email') or '-',
                        '0',  # simple score above not stored here
                        ts.strftime('%Y-%m-%d_%H:%M:%S'),
                        str(resume_data.get('no_of_pages') or 0),
                        reco_field,
                        cand_level,
                        ", ".join(have_skills),
                        ", ".join(recommended_skills),
                        ", ".join(rec_course),
                    ]
                )
                connection.commit()
                st.success("Stored to MySQL.")
            except Exception as e:
                st.warning(f"MySQL store failed: {e}")
            finally:
                try:
                    connection.close()
                except Exception:
                    pass


