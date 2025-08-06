
?? My AI Therapist: Your AI Mental Assistant
?? Project Overview
My AI Therapist is an advanced AI-powered virtual psychological assistant designed to provide immediate and private emotional support to users. In our busy world, where access to specialized psychological support can be challenging and social stigma often exists, this project offers a safe and confidential space for individuals to express themselves and receive round-the-clock support.

Our vision is for this system to be a primary point of support that encourages self-reflection and provides a space for expression, rather than being a substitute for human therapists. The project aims to bridge the gap in access to mental health support and assist psychological professionals by analyzing behavioral and emotional patterns.

?? Key Objectives
Interactive Chatbot: Building a conversational agent capable of natural and coherent dialogues.

Emotion Analysis: Enabling AI to analyze user texts and accurately determine their emotional state.

Intelligent and Personalized Responses: Generating responses relevant to the conversation context and detected emotions, focusing on empathy and solution-oriented guidance.

Multilingual Support: The ability to interact in both Arabic and English to expand accessibility.

User-Friendly Experience: Designing a simple and intuitive interface for seamless and comfortable interaction.

??? Technologies Used
The project relies on a set of modern and reliable technologies across the frontend, backend, and AI components:

Frontend
HTML: For the structure of the web page and its elements.

CSS: For visual design, styling, and ensuring an attractive and responsive user interface.

JavaScript: For client-side interactive logic, such as sending messages, updating conversations in real-time, and managing UI behavior.

Backend
Flask (Python Web Framework): A lightweight Python web framework used to run the web server, manage API requests, and interact with the database.

Flask-SQLAlchemy: To connect Flask to a SQLite database for storing users, chat sessions, and messages.

Flask-Login: For managing user sessions, login, and registration.

AI & Machine Learning
Python: The primary programming language for developing AI logic and the backend.

Pandas: For data manipulation and analysis.

NLTK (Natural Language Toolkit): For natural language processing (text cleaning, lemmatization, stop word removal).

Scikit-learn: For training traditional machine learning models (e.g., Logistic Regression, LinearSVC, RandomForest) and text transformation (TF-IDF).

Imblearn (SMOTE, RandomOverSampler): For handling imbalanced data in training sets.

Google Gemini 2.0 Flash API: For generating intelligent and powerful chatbot responses.

Joblib: For saving and loading trained models and vectorizers.

Matplotlib & Seaborn: For creating plots and data visualization.

?? Technical Details: How the Project Works
The project is built upon two fundamental pillars: emotion understanding and intelligent response generation.

1. Emotion Analysis Model
This is the brain that enables the psychological assistant to understand the user's emotional state.

Data Collection and Preprocessing:

Data is loaded from the rtdx.csv file, which contains texts labeled with specific emotions.

A comprehensive text cleaning process is applied using the clean_text function, which converts characters to lowercase, removes links, non-alphabetic characters, excessive spaces, applies lemmatization, and removes stop words. This ensures text standardization before training.

Data Splitting: Data is divided into training (90%) and testing (10%) sets using train_test_split with stratify=y. This ensures a balanced representation of emotion classes in both sets, which is crucial for imbalanced data.

Text Transformation to Numerical Features (TF-IDF Vectorization):

Texts are converted into numerical vectors using TfidfVectorizer. This metric reflects the importance of a word in a document relative to the entire corpus. It's configured to capture up to 17,000 features using ngram_range=(1,2) for Unigrams and Bigrams, and sublinear_tf=True to reduce the impact of highly frequent words.

Handling Imbalanced Classes:

To ensure the model does not bias towards more frequent classes, Oversampling strategies like SMOTE (Synthetic Minority Over-sampling Technique) and RandomOverSampler were used. These techniques create synthetic examples for minority classes, improving the model's ability to recognize them.

class_weight='balanced' was also used within classification models (like Logistic Regression and LinearSVC) to compensate for class imbalance.

Data Augmentation:

The Synonym Replacement technique was applied to augment the training data. This method replaces random words in the text with their synonyms, creating new training examples and helping the model generalize better.

Model Training and Selection (using GridSearchCV and Pipeline):

Pipeline was used to integrate TfidfVectorizer, Sampler (if used), and Classifier steps into a single process.

Several advanced emotion analysis models were trained and tested, including:

Logistic Regression: A powerful and efficient linear model.

LinearSVC (Linear Support Vector Classifier): A linear version of Support Vector Machines, known for its effectiveness in text classification.

RandomForestClassifier: An ensemble model based on decision trees.

VotingClassifier (Ensemble Model): An ensemble model that combines the predictions of Logistic Regression, LinearSVC, and RandomForestClassifier. Why VotingClassifier? Because it leverages the strengths of each individual model, reduces individual errors, leading to more stable and higher accuracy performance.

GridSearchCV was used for comprehensive hyperparameter tuning for each model using 5-fold cross-validation (cv=5) and scoring='f1_weighted' to ensure reliable and accurate evaluation, especially with imbalanced data.

Evaluation and Saving:

Each model's performance is evaluated on the independent test set using metrics like the Classification Report (including Precision, Recall, and F1-score for each class) and Weighted F1-score as a key metric for overall performance on imbalanced data.

A Confusion Matrix is displayed for each model, visually showing how the model classifies each emotion class and helping identify emotions it might confuse.

The best overall model (which achieved the highest Weighted F1-score) is saved as best_emotion_model_pipeline.joblib using joblib, allowing it to be loaded and used directly in the application.

2. Intelligent and Empathetic Response Generation
This is the part that makes the psychological assistant speak and interact with the user, leveraging the emotion understanding provided by the emotion analysis model.

Strategic Decision (Using Google Gemini 2.0 Flash API):

Instead of attempting to train our own Large Language Model (LLM) for response generation, which would require vast amounts of data, immense computational resources, and complex infrastructure, we leveraged the power of advanced generative AI models available via API, specifically Google Gemini 2.0 Flash.

This decision allowed us to focus on the quality of emotion analysis and the user interface, while relying on Gemini's superior language generation capabilities, ensuring natural, professional, and empathetic responses.

Integration Concept (Hybrid Approach):

We send Gemini not only the user's message but also the specific emotion detected by our custom emotion analysis model.

This collaboration between our trained model (for emotion understanding) and Gemini (for language generation) ensures the strength and high quality of the responses, making them more personalized and appropriate for the user's emotional state, thus ensuring a coherent and effective dialogue.

Conversation Context Management:

Since Large Language Models (LLMs) are "stateless," the entire conversation history (previous user and bot messages) is stored on the frontend and sent with each new user request to the backend. This history is then passed to the Gemini API, allowing the model to understand the conversation's context and provide coherent responses.

System Instructions:

Gemini is explicitly instructed to act as a "specialized and supportive psychological assistant" to ensure its responses are professional, empathetic, and geared towards self-help.

?? Key Challenges and Strategic Solutions
We faced significant challenges during project development, each requiring a thoughtful solution:

Challenge 1: Generating intelligent and empathetic responses with high-quality Natural Language Processing (NLP).

Problem: Training a custom Large Language Model (LLM) for response generation requires immense resources (data, computation, time) that were not available.

Solution: Leveraging the power of Google Gemini 2.0 Flash API through integration, which allowed us to focus on emotion analysis quality and the user interface while ensuring high-quality responses.

Challenge 2: Accuracy of Arabic emotion analysis.

Problem: Our current emotion analysis model (Logistic Regression) was trained exclusively on English data, limiting its accuracy when processing Arabic texts.

Current Solution: This limitation is communicated to the user in the application interface.

Future Solution: Our plan is to train a dedicated Arabic emotion analysis model in future versions for a radical improvement in this functionality.

Challenge 3: Managing conversation context for Large Language Models.

Problem: LLMs are "stateless," meaning they do not inherently remember previous conversations between requests. This poses a challenge for maintaining long conversation contexts.

Solution: The entire conversation history (user and bot messages) is stored on the frontend (using JavaScript) and sent with each new user message to the backend. This history is then passed to the Gemini API, allowing the model to understand the conversation's context and provide coherent responses.

?? Future Steps
Develop a dedicated Arabic emotion analysis model to significantly improve accuracy.

Implement user mood tracking and provide statistics over time to help users understand their emotional patterns.

Integrate guided psychological exercises (e.g., relaxation techniques or mindfulness) to provide more practical support.

Further personalize conversations by enabling the chatbot to remember key user information across sessions.

Add voice integration (speech-to-text and text-to-speech) for a more natural and convenient interaction.

?? Usage
Register/Login: Upon opening the application, create a new account or log in if you already have one.

Enter Name: After logging in, the chatbot will ask for your name to personalize the experience.

Select Language: You can switch between Arabic and English from the dropdown menu in the sidebar.

Start Conversation: Begin typing your message in the input field and press the send button.

Interaction: The chatbot will receive your message, analyze your emotions, and then generate an empathetic and guiding response.

Chat History: You can view your previous chat sessions from the sidebar and return to them at any time.

?? Team and Supervisors
This project was the result of a collaborative and diligent effort:

Team Members:

Abdelghany Ashraf

Abdelrahman Ali

Hagar Mahmoud

Raneem Mohammed

Shaimaa Mohammed

Youssef Mohamed

Supervisors:

Eng. Mahmoud Hefny

Eng. Ahmed Mohammed

We are very grateful for their valuable guidance and continuous support throughout the project journey.

?? License
This project is licensed under the MIT License. Please refer to the LICENSE file for more details.

Thank you for your support and interest in My AI Therapist!
