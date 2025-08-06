// ✅ متغيرات عامة
const chatContainer = document.getElementById('chat-container');
const userInput = document.getElementById('user-input');
const sendButton = document.getElementById('send-button');
const languageSelect = document.getElementById('language-select');
const newChatBtn = document.getElementById('new-chat-btn');
const chatList = document.getElementById('chat-list');
const toggleSidebarBtn = document.getElementById('toggle-sidebar-btn');
const sidebar = document.querySelector('.sidebar');
const userGreeting = document.getElementById('user-greeting');
const sidebarTitle = document.getElementById('sidebar-title');
const logoutLink = document.getElementById('logout-link');
const endSessionButton = document.getElementById('end-session-button'); // 👈 زر إنهاء الجلسة

let chatHistory = [];
let currentSessionId = null;
let selectedLanguage = localStorage.getItem('selectedLanguage') || 'ar'; // تحميل اللغة المحفوظة

// 🌐 وظيفة لعرض الرسائل في واجهة الدردشة
function displayMessage(sender, text) { // 👈 تم إزالة معلمة sentiment
    const messageElement = document.createElement('div');
    messageElement.className = `message ${sender}`;

    const textNode = document.createElement('p');
    textNode.textContent = text;
    messageElement.appendChild(textNode);
    chatContainer.appendChild(messageElement);
    chatContainer.scrollTop = chatContainer.scrollHeight; // التمرير لأسفل
}

// 💬 وظيفة إرسال الرسائل
async function sendMessage() {
    const message = userInput.value.trim();
    if (!message) return;

    displayMessage('user', message); // عرض رسالة المستخدم
    chatHistory.push({ role: 'user', parts: [{ text: message }] }); // إضافة لـ chatHistory
    userInput.value = ''; // مسح حقل الإدخال

    // عرض رسالة "جاري الكتابة..."
    const typingIndicator = document.createElement('div');
    typingIndicator.className = 'message bot typing-indicator';
    typingIndicator.textContent = selectedLanguage === 'ar' ? 'جاري الكتابة...' : 'Typing...';
    chatContainer.appendChild(typingIndicator);
    chatContainer.scrollTop = chatContainer.scrollHeight;

    try {
        const response = await fetch('/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                message: message,
                chat_history: chatHistory,
                session_id: currentSessionId,
                language: selectedLanguage
            })
        });

        chatContainer.removeChild(typingIndicator); // إزالة مؤشر الكتابة

        if (!response.ok) {
            const errorData = await response.json();
            displayMessage('bot', errorData.reply || (selectedLanguage === 'ar' ? 'حدث خطأ في الخادم.' : 'Server error occurred.'));
            return;
        }

        const data = await response.json();
        const botReply = data.reply;
        currentSessionId = data.session_id; // تحديث معرف الجلسة

        displayMessage('bot', botReply); // 👈 عرض الرد فقط
        chatHistory.push({ role: 'model', parts: [{ text: botReply }] }); // إضافة رد الروبوت لـ chatHistory

        // تحديث عنوان الجلسة في الشريط الجانبي إذا كانت جلسة جديدة
        if (chatHistory.length === 2) { // بعد أول رسالة من المستخدم ورد الروبوت
            loadChatSessions(); // إعادة تحميل قائمة المحادثات لتحديث العنوان
        }

    } catch (error) {
        console.error('Error:', error);
        chatContainer.removeChild(typingIndicator);
        displayMessage('bot', selectedLanguage === 'ar' ? 'عذراً، حدث خطأ أثناء الاتصال. يرجى المحاولة مرة أخرى.' : 'Sorry, an error occurred during communication. Please try again.');
    }
}

// 🔚 وظيفة إنهاء الجلسة وطلب التقرير
async function endSession() {
    if (!currentSessionId) {
        alert(selectedLanguage === 'ar' ? 'لا توجد جلسة نشطة لإنهاءها.' : 'No active session to end.');
        return;
    }

    // عرض رسالة "جاري إعداد التقرير..."
    const loadingIndicator = document.createElement('div');
    loadingIndicator.className = 'message bot typing-indicator';
    loadingIndicator.textContent = selectedLanguage === 'ar' ? 'جاري إعداد تقرير الجلسة...' : 'Generating session report...';
    chatContainer.appendChild(loadingIndicator);
    chatContainer.scrollTop = chatContainer.scrollHeight;

    try {
        const response = await fetch('/end_session', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                session_id: currentSessionId,
                language: selectedLanguage
            })
        });

        chatContainer.removeChild(loadingIndicator); // إزالة مؤشر التحميل

        if (!response.ok) {
            const errorData = await response.json();
            displayMessage('bot', errorData.report || (selectedLanguage === 'ar' ? 'حدث خطأ في الخادم أثناء إعداد التقرير.' : 'Server error occurred while generating report.'));
            return;
        }

        const data = await response.json();
        const sessionReport = data.report;

        // عرض التقرير في واجهة الدردشة
        displayMessage('bot', sessionReport);

        // بعد عرض التقرير، يمكننا بدء جلسة جديدة تلقائياً
        startNewChat();
        alert(selectedLanguage === 'ar' ? 'تم إنهاء الجلسة وعرض التقرير. يمكنك الآن بدء محادثة جديدة.' : 'Session ended and report displayed. You can now start a new chat.');

    } catch (error) {
        console.error('Error ending session:', error);
        chatContainer.removeChild(loadingIndicator);
        displayMessage('bot', selectedLanguage === 'ar' ? 'عذراً، حدث خطأ أثناء إنهاء الجلسة وإعداد التقرير. يرجى المحاولة مرة أخرى.' : 'Sorry, an error occurred while ending the session and generating the report. Please try again.');
    }
}


// 🔄 وظيفة تحميل المحادثات السابقة
async function loadChatSessions() {
    try {
        const response = await fetch('/get_chats');
        if (!response.ok) {
            console.error('Failed to load chat sessions:', response.statusText);
            return;
        }
        const data = await response.json();
        chatList.innerHTML = ''; // مسح القائمة الحالية

        if (data.chats && data.chats.length > 0) {
            data.chats.forEach(chat => {
                const li = document.createElement('li');
                li.textContent = chat.title;
                li.dataset.sessionId = chat.id;
                li.title = chat.created_at; // عرض تاريخ الإنشاء عند التحويم
                li.addEventListener('click', () => loadSessionMessages(chat.id));
                chatList.appendChild(li);
            });
        } else {
            chatList.innerHTML = `<li>${selectedLanguage === 'ar' ? 'لا توجد محادثات سابقة.' : 'No previous chats.'}</li>`;
        }
    } catch (error) {
        console.error('Error loading chat sessions:', error);
    }
}

// 📜 وظيفة تحميل رسائل جلسة معينة
async function loadSessionMessages(sessionId) {
    try {
        const response = await fetch(`/get_session/${sessionId}`);
        if (!response.ok) {
            console.error('Failed to load session messages:', response.statusText);
            return;
        }
        const data = await response.json();
        chatContainer.innerHTML = ''; // مسح المحادثة الحالية
        chatHistory = []; // مسح سجل المحادثة الحالي
        currentSessionId = sessionId; // تعيين معرف الجلسة الحالية

        data.messages.forEach(msg => {
            displayMessage(msg.sender, msg.text);
            chatHistory.push({ role: msg.sender, parts: [{ text: msg.text }] });
        });
        // إخفاء الشريط الجانبي بعد تحميل الجلسة
        sidebar.classList.add('hidden');
    } catch (error) {
        console.error('Error loading session messages:', error);
    }
}

// 🆕 وظيفة بدء محادثة جديدة
function startNewChat() {
    chatContainer.innerHTML = '';
    chatHistory = [];
    currentSessionId = null; // إعادة تعيين معرف الجلسة
    displayMessage('bot', selectedLanguage === 'ar' ? `أهلاً ${username}! أنا هنا لأستمع إليك. كيف يمكنني مساعدتك اليوم؟` : `Hello ${username}! I'm here to listen. How can I help you today?`);
    loadChatSessions(); // إعادة تحميل قائمة المحادثات لتحديث العنوان
    sidebar.classList.add('hidden'); // إخفاء الشريط الجانبي
}

// 🔄 وظيفة تحديث نصوص الواجهة بناءً على اللغة المختارة
function updateUIForLanguage() {
    if (selectedLanguage === 'ar') {
        document.documentElement.lang = 'ar';
        document.documentElement.dir = 'rtl';
        userInput.placeholder = 'اكتب رسالتك...';
        sendButton.textContent = 'إرسال';
        newChatBtn.title = 'محادثة جديدة';
        sidebarTitle.textContent = 'محادثات سابقة';
        logoutLink.textContent = 'خروج';
        userGreeting.textContent = `مرحباً بك، ${username}!`;
        endSessionButton.textContent = 'إنهاء الجلسة'; // 👈 تحديث نص الزر
    } else {
        document.documentElement.lang = 'en';
        document.documentElement.dir = 'ltr';
        userInput.placeholder = 'Type your message...';
        sendButton.textContent = 'Send';
        newChatBtn.title = 'New Chat';
        sidebarTitle.textContent = 'Previous Chats';
        logoutLink.textContent = 'Logout';
        userGreeting.textContent = `Welcome, ${username}!`;
        endSessionButton.textContent = 'End Session'; // 👈 تحديث نص الزر
    }
    // إعادة عرض الرسائل الافتراضية إذا كانت محادثة جديدة
    if (chatHistory.length === 0) {
        displayMessage('bot', selectedLanguage === 'ar' ? `أهلاً ${username}! أنا هنا لأستمع إليك. كيف يمكنني مساعدتك اليوم؟` : `Hello ${username}! I'm here to listen. How can I help you today?`);
    } else {
        // إذا كانت هناك محادثة جارية، أعد تحميلها لتحديث النصوص
        loadSessionMessages(currentSessionId);
    }
    localStorage.setItem('selectedLanguage', selectedLanguage); // حفظ اللغة المختارة
}

// ⚡️ إضافة مستمعي الأحداث (Event Listeners)
sendButton.addEventListener('click', sendMessage);
userInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        sendMessage();
    }
});
languageSelect.addEventListener('change', (e) => {
    selectedLanguage = e.target.value;
    updateUIForLanguage();
});
newChatBtn.addEventListener('click', startNewChat);
toggleSidebarBtn.addEventListener('click', () => {
    sidebar.classList.toggle('hidden');
});
endSessionButton.addEventListener('click', endSession); // 👈 إضافة مستمع لزر إنهاء الجلسة

// 🚀 تهيئة التطبيق عند التحميل
document.addEventListener('DOMContentLoaded', () => {
    // تعيين اللغة الافتراضية أو المحفوظة
    languageSelect.value = selectedLanguage;
    updateUIForLanguage(); // تحديث الواجهة بناءً على اللغة

    // عرض رسالة الترحيب واسم المستخدم
    userGreeting.textContent = selectedLanguage === 'ar' ? `مرحباً بك، ${username}!` : `Welcome, ${username}!`;

    // بدء محادثة جديدة أو تحميل الجلسات السابقة
    startNewChat(); // نبدأ بمحادثة جديدة افتراضياً
    loadChatSessions(); // ثم نحمل قائمة المحادثات السابقة
});
