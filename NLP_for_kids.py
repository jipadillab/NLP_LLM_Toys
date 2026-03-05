import streamlit as st
import pandas as pd
import time
import plotly.express as px
from groq import Groq
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
import nltk

# Descargar recursos de NLTK
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Configuración de la página
st.set_page_config(page_title="Taller NLP & LLM - EAFIT", layout="wide")

# --- Funciones Modulares ---
def procesar_nlp_clasico(texto):
    """Genera BoW y TF-IDF a partir de un texto."""
    textos = [texto] if isinstance(texto, str) else texto
    
    # Bolsa de Palabras (BoW)
    vectorizador_bow = CountVectorizer()
    bow_matriz = vectorizador_bow.fit_transform(textos)
    df_bow = pd.DataFrame(bow_matriz.toarray(), columns=vectorizador_bow.get_feature_names_out())
    
    # TF-IDF
    vectorizador_tfidf = TfidfVectorizer()
    tfidf_matriz = vectorizador_tfidf.fit_transform(textos)
    df_tfidf = pd.DataFrame(tfidf_matriz.toarray(), columns=vectorizador_tfidf.get_feature_names_out())
    
    return df_bow, df_tfidf

def generar_ngrams(texto, n):
    """Genera N-gramas y sus frecuencias."""
    vectorizador = CountVectorizer(ngram_range=(n, n))
    matriz = vectorizador.fit_transform([texto])
    frecuencias = matriz.sum(axis=0).A1
    df_ngrams = pd.DataFrame({'N-grama': vectorizador.get_feature_names_out(), 'Frecuencia': frecuencias})
    return df_ngrams.sort_values(by='Frecuencia', ascending=False)

# --- Interfaz de Usuario ---
st.title("🤖 Taller Interactivo: El Cerebro de los Robots (NLP y LLMs)")
st.markdown("Maestría en Ciencia de Datos - Universidad EAFIT | Periodo 2026-1")

# Seguridad: Input de API Key
api_key = st.sidebar.text_input("Ingresa tu Groq API Key:", type="password")

# Pestañas del Dashboard
tab1, tab2 = st.tabs(["1. Aprender a Leer (NLP Clásico)", "2. El Loro Inteligente (LLM Playground)"])

with tab1:
    st.header("🧩 ¿Cómo leen las computadoras?")
    st.info("Para que una computadora entienda una frase, primero debe contar sus palabras y descubrir cuáles son las más importantes.")
    
    texto_prueba = st.text_area("Escribe una historia corta o un texto aquí:", 
                                "El procesamiento de lenguaje natural es fascinante. El lenguaje es el vestido del pensamiento.")
    
    if st.button("Analizar Texto"):
        if texto_prueba:
            df_bow, df_tfidf = procesar_nlp_clasico([texto_prueba])
            
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Bolsa de Palabras (BoW)")
                st.caption("Cuenta cuántas veces aparece cada palabra de forma exacta.")
                st.dataframe(df_bow.T, use_container_width=True)
            
            with col2:
                st.subheader("Importancia (TF-IDF)")
                st.caption("Calcula qué tan única y especial es una palabra en el texto.")
                st.dataframe(df_tfidf.T, use_container_width=True)
                
            st.divider()
            
            st.subheader("🔗 Análisis de N-gramas")
            col_bi, col_tri = st.columns(2)
            
            with col_bi:
                df_bigrams = generar_ngrams(texto_prueba, 2)
                fig_bi = px.bar(df_bigrams.head(10), x='N-grama', y='Frecuencia', title="Bi-gramas (Pares de palabras)")
                st.plotly_chart(fig_bi, use_container_width=True)
                
            with col_tri:
                df_trigrams = generar_ngrams(texto_prueba, 3)
                fig_tri = px.bar(df_trigrams.head(10), x='N-grama', y='Frecuencia', title="Tri-gramas (Tríos de palabras)")
                st.plotly_chart(fig_tri, use_container_width=True)

with tab2:
    st.header("🧠 Laboratorio de LLM: Crea tu Agente")
    st.write("Juega con la imaginación del modelo ajustando la temperatura.")
    
    if not api_key:
        st.warning("Por favor, ingresa tu API Key de Groq en la barra lateral para usar esta sección.")
    else:
        cliente_groq = Groq(api_key=api_key)
        
        col_ctrl, col_chat = st.columns([1, 2])
        
        with col_ctrl:
            st.subheader("Controles del Cerebro")
            modelo_seleccionado = st.selectbox("Elige el modelo:", ["llama-3.3-70b-versatile", "llama3-8b-8192"])
            temperatura = st.slider("Temperatura (Creatividad):", min_value=0.0, max_value=2.0, value=0.7, step=0.1)
            rol_agente = st.text_input("Rol del Agente:", value="Eres un profesor experto y amable que explica cosas a niños.")
            
        with col_chat:
            st.subheader("Conversación")
            prompt_usuario = st.text_area("Hazle una pregunta a tu agente:")
            
            if st.button("Enviar Pregunta"):
                if prompt_usuario:
                    inicio_tiempo = time.time()
                    
                    try:
                        respuesta = cliente_groq.chat.completions.create(
                            messages=[
                                {"role": "system", "content": rol_agente},
                                {"role": "user", "content": prompt_usuario}
                            ],
                            model=modelo_seleccionado,
                            temperature=temperatura,
                        )
                        
                        fin_tiempo = time.time()
                        latencia = fin_tiempo - inicio_tiempo
                        texto_respuesta = respuesta.choices[0].message.content
                        
                        # Extraer TPS si está disponible en los metadatos de Groq
                        tps = "N/A"
                        if hasattr(respuesta, 'usage') and hasattr(respuesta.usage, 'completion_tokens'):
                            tokens = respuesta.usage.completion_tokens
                            tps = round(tokens / latencia, 2)
                        
                        st.success("🤖 Respuesta del Agente:")
                        st.write(texto_respuesta)
                        
                        st.divider()
                        st.subheader("📊 Métricas de Desempeño")
                        st.info(f"⏱️ **Latencia de Respuesta:** {latencia:.2f} segundos\n\n⚡ **Tokens por Segundo (TPS):** {tps}")
                        
                    except Exception as e:
                        st.error(f"Error al conectar con Groq: {e}")
