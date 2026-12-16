from pathlib import Path
import hashlib,io,json,re,os
import pandas as pd
import streamlit as st
import plotly.express as px
from motor import Motor
from historial import Historial

st.set_page_config(page_title='OpinionIA Business | Opiniones de restaurantes',page_icon=':material/restaurant:',layout='wide')
ROOT=Path(__file__).resolve().parent
MODELS=Path(os.environ.get('OPINIONIA_MODELS',str(ROOT.parent/'modelos_finales')))
WEB=os.environ.get('OPINIONIA_WEB','0')=='1'
DARK=st.context.theme.type=='dark'
SENTIMENT_COLORS=({'Positivo':'#94DB8C','Negativo':'#FF9F89','Neutral':'#F4D05D'} if DARK else {'Positivo':'#148345','Negativo':'#C84536','Neutral':'#A16C00'})
CHART_SENTIMENT_COLORS=({'Positivo':'#16A6E8','Negativo':'#F16D54','Neutral':'#A475E5'} if DARK else {'Positivo':'#008BCC','Negativo':'#E65D45','Neutral':'#8855C9'})
PLOT_TEXT='#F4EBDD' if DARK else '#352B24'
PLOT_GRID='#7A6B5F' if DARK else '#D7C9B5'
MODEL_COLORS=({'LSTM':'#EC963A','BiLSTM':'#A475E5','BETO':'#16A6E8'} if DARK else {'LSTM':'#D88326','BiLSTM':'#8855C9','BETO':'#008BCC'})

def presentar_grafico(fig):
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font_color=PLOT_TEXT)
    fig.update_xaxes(gridcolor=PLOT_GRID,zerolinecolor=PLOT_GRID)
    fig.update_yaxes(gridcolor=PLOT_GRID,zerolinecolor=PLOT_GRID)
    return fig

with st.sidebar:
    st.title('OpinionIA', icon=':material/restaurant:')
    st.caption('OPINIONES DE RESTAURANTES')
    st.image(str(ROOT/'assets'/'restaurante_dorado.png'),width='stretch',alt='Hamburguesa artesanal y café con iluminación dorada')
    with st.expander('Apariencia',icon=':material/contrast:'):
        st.write('Elige modo oscuro o claro desde el menú ⋮ de la esquina superior derecha: Settings → Appearance → Dark o Light.')
        st.caption('Panel en tonos miel, crema y café. Los botones verdes indican las acciones principales.')
    st.space('small')
    folder=MODELS
    if not WEB:
        with st.expander('Configuración técnica', icon=':material/tune:'):
            folder=Path(st.text_input('Carpeta de modelos',str(MODELS)))
if not (folder/'config.json').is_file():
    st.error('No se encontró config.json en la carpeta de modelos finales.'); st.stop()
config=json.loads((folder/'config.json').read_text(encoding='utf-8'))
version='final-'+hashlib.sha256((folder/'config.json').read_bytes()).hexdigest()[:12]
names=list(config['metadata'])
with st.sidebar:
    page=st.radio('¿Qué deseas hacer?', ['Dashboard','Análisis individual','Análisis masivo','Comparación neuronal','Historial y reportes'], format_func=lambda x:{'Dashboard':'Resumen de opiniones','Análisis individual':'Probar un comentario','Análisis masivo':'Analizar un archivo','Comparación neuronal':'Comparar los modelos','Historial y reportes':'Consultar y descargar' }[x],key='pagina')
    st.space('small')
    name=st.selectbox('Modelo activo',names,index=names.index(config['winner']))
    st.badge('Recomendado: '+config['winner'],icon=':material/verified:',color='green')
    st.caption('BETO es el modelo recomendado según los resultados de validación.')
    st.space('small')
    st.caption('Proyecto final de Redes Neuronales · UNAP')
    st.caption('Tus resultados duran esta sesión. Descárgalos antes de salir.' if WEB else 'Los resultados se guardan en este equipo.')
@st.cache_resource(max_entries=1)
def cargar(folder,name): return Motor(folder,name)
class HistorialSesion:
    def leer(self): return st.session_state.setdefault('historial_web',[])
    def guardar(self,rows): self.leer().extend(rows)
    def limpiar(self): st.session_state.historial_web=[]
historial=HistorialSesion() if WEB else Historial(ROOT/'almacen_local'/'historial.sqlite3')
if 'ultimo' not in st.session_state: st.session_state.ultimo={}

def encabezado(titulo,descripcion,icono):
    st.title(titulo,icon=icono)
    st.caption(descripcion)
    st.space('small')

def aviso_modelo():
    st.caption('Prototipo académico: revisa las predicciones antes de tomar decisiones. La puntuación no es una probabilidad calibrada.')

def abrir_analisis():
    st.session_state.pagina='Análisis individual'

def analizar(textos,fechas=None):
    # Entrenamiento a nivel de oración: separar reseñas largas sin descartar sus frases.
    frases=[]; indices=[]
    for i,t in enumerate(textos):
        for s in re.split(r'(?<=[.!?])\s+|\n+',t.strip()):
            if s.strip(): frases.append(s.strip()); indices.append(i)
    if not frases: return []
    motor=cargar(str(folder),name); pred=motor.analizar(frases)
    grupos=[{} for _ in textos]
    for i,items in zip(indices,pred):
        for p in items:
            old=grupos[i].get(p['Etiqueta'])
            if old is None or p['Puntuación']>old['Puntuación']: grupos[i][p['Etiqueta']]=p
    return [{'Comentario':t,'Fecha':str(fechas[i]) if fechas is not None and pd.notna(fechas[i]) else '', 'Modelo':name,'Version':version,'Predicciones':list(grupos[i].values())} for i,t in enumerate(textos)]

def ejecutar(textos,fechas=None):
    try:
        with st.spinner('Cargando modelo y analizando comentarios…'):
            rows=analizar(textos,fechas)
        historial.guardar(rows); st.session_state.ultimo[page]=rows; return rows
    except Exception as e: st.error(f'No se pudo ejecutar el modelo: {e}'); return []

def tabla(rows):
    return pd.DataFrame([{'ID':r.get('ID',i+1),'Comentario':r['Comentario'],'Fecha':r['Fecha'],'Modelo':r['Modelo'],'Version':r.get('Version','anterior/no identificada'),**p} for i,r in enumerate(rows) for p in (r['Predicciones'] or [{'Aspecto':'Sin detección','Sentimiento':'Sin detección','Puntuación':None,'Etiqueta':''}])])

def mostrar(rows):
    if rows:
        st.subheader('2. Lo que identificó el modelo',icon=':material/psychology:')
        if len(rows)==1:
            for pred in rows[0]['Predicciones']:
                color={'Positivo':'green','Negativo':'red','Neutral':'orange'}[pred['Sentimiento']]
                with st.container(border=True):
                    st.badge(pred['Sentimiento'],color=color)
                    st.write('**'+pred['Aspecto']+'**')
                    st.caption({'Positivo':'El comentario expresa una valoración favorable sobre este tema.','Negativo':'El comentario expresa una crítica sobre este tema.','Neutral':'El comentario menciona este tema sin una valoración clara.'}[pred['Sentimiento']])
            if not rows[0]['Predicciones']: st.info('El modelo no identificó aspectos con suficiente puntuación. Prueba una frase más concreta.')
        df=tabla(rows)
        palette={**SENTIMENT_COLORS,'Sin detección':'#C8BBA9' if DARK else '#716251'}
        styled=df.style.map(lambda v: f'color: {palette.get(v, "inherit")}; font-weight: 600',subset=['Sentimiento'])
        with st.container(border=True):
            st.subheader('Resultados',icon=':material/table_chart:')
            st.dataframe(styled,hide_index=True,width='stretch',alt='Predicciones por comentario, aspecto y sentimiento',column_config={'Puntuación':st.column_config.NumberColumn(format='%.3f'),'Version':None,'Etiqueta':None,'ID':None})
        st.caption('Un aspecto es un tema de la opinión, como comida o atención. Una opinión puede valorar varios temas. La puntuación es una señal interna del modelo, no un porcentaje de certeza.')
        b=io.BytesIO(); df.to_excel(b,index=False)
        with st.container(horizontal=True):
            st.download_button('Descargar CSV',df.to_csv(index=False).encode('utf-8-sig'),'opinionia_resultados.csv','text/csv',icon=':material/download:')
            st.download_button('Descargar Excel',b.getvalue(),'opinionia_resultados.xlsx',icon=':material/download:')

if page=='Análisis individual':
    encabezado('Analiza una opinión','Descubre qué aspectos menciona un cliente y el sentimiento asociado.',':material/edit_note:')
    with st.container(border=True):
        st.subheader('1. Escribe o elige un ejemplo',icon=':material/chat:')
        examples=['La comida estuvo excelente, pero el servicio fue lento y el precio demasiado alto.','El ambiente es agradable y la atención fue excelente.','La comida llegó fría y las bebidas estaban caras.']
        def usar_ejemplo():
            if st.session_state.ejemplo: st.session_state.comentario_individual=st.session_state.ejemplo
        st.selectbox('Ejemplos para probar',examples,index=None,placeholder='Selecciona un ejemplo opcional',key='ejemplo',on_change=usar_ejemplo)
        st.caption('Ejemplos redactados para demostración. Al analizarlos se ejecuta el modelo real.')
        text=st.text_area('Comentario en español',height=170,placeholder='Ejemplo: La comida estuvo deliciosa, pero el servicio fue lento.',key='comentario_individual')
        st.caption('Puedes escribir varias frases. El sistema combina los aspectos detectados en cada una.')
        pressed=st.button('Analizar comentario',type='primary',icon=':material/auto_awesome:',width='stretch')
    if pressed:
        if not text.strip(): st.warning('Escribe un comentario primero.')
        else: ejecutar([text.strip()])
    mostrar(st.session_state.ultimo.get(page,[]))
    aviso_modelo()
elif page=='Análisis masivo':
    encabezado('Analiza un archivo','Importa comentarios y obtén resultados listos para explorar o descargar.',':material/upload_file:')
    demo=pd.read_csv(ROOT/'comentarios_demo.csv')
    buf=io.BytesIO(); demo.to_excel(buf,index=False)
    with st.container(border=True):
        st.subheader('Carga de datos',icon=':material/dataset:')
        st.caption('Formato CSV o Excel · Hasta 500 comentarios por ejecución')
        f=st.file_uploader('Selecciona un archivo CSV o Excel',type=['csv','xlsx'])
        with st.container(horizontal=True):
            st.download_button('Plantilla CSV',demo.to_csv(index=False).encode('utf-8-sig'),'comentarios_demo.csv',icon=':material/download:')
            st.download_button('Plantilla Excel',buf.getvalue(),'comentarios_demo.xlsx',icon=':material/download:')
        st.caption('La plantilla contiene ejemplos redactados para probar la app; no son opiniones reales ni datos de evaluación.')
    if f:
        try:
            df=pd.read_csv(f,sep=None,engine='python') if f.name.lower().endswith('.csv') else pd.read_excel(f)
            if df.empty: st.warning('Archivo vacío.'); st.stop()
            with st.container(border=True):
                st.subheader('Vista previa y columnas',icon=':material/view_list:')
                st.dataframe(df.head(10),hide_index=True,width='stretch',alt='Primeras diez filas del archivo importado')
                c1,c2=st.columns(2)
                col=c1.selectbox('Columna de comentarios',df.columns)
                date=c2.selectbox('Columna de fechas (opcional)',['Sin fecha',*df.columns])
                valid=df[col].notna() & df[col].astype(str).str.strip().ne(''); subset=df.loc[valid]
                st.caption(f'{len(subset)} comentarios válidos · {len(df)-len(subset)} filas vacías omitidas')
                pressed=st.button('Analizar archivo',type='primary',icon=':material/auto_awesome:',width='stretch')
            if pressed:
                if len(subset)>500 or not len(subset): st.warning('Selecciona entre 1 y 500 comentarios válidos.')
                else: ejecutar(subset[col].astype(str).tolist(),pd.to_datetime(subset[date],errors='coerce').tolist() if date!='Sin fecha' else None)
        except Exception as e: st.error(f'Error al leer el archivo: {e}')
    mostrar(st.session_state.ultimo.get(page,[]))
    aviso_modelo()
elif page=='Comparación neuronal':
    encabezado('¿Qué modelo obtuvo mejores resultados?','Comparamos las predicciones con las respuestas correctas del conjunto de evaluación.',':material/model_training:')
    p=folder/'comparacion.csv'
    if p.exists():
        df=pd.read_csv(p)
        best=df.loc[df['validation_f1_micro'].idxmax()]
        a,b,c=st.columns(3)
        a.metric('Modelo recomendado',best['name'],border=True)
        b.metric('F1 micro · validación',f"{best['validation_f1_micro']:.3f}",border=True)
        c.metric('F1 micro · prueba',f"{best['f1_micro']:.3f}",border=True)
        with st.container(border=True):
            st.subheader('Compara un resultado a la vez',icon=':material/leaderboard:')
            metrics={
                'Aspecto y sentimiento juntos':('f1_micro','F1 micro de pares','Evalúa si el modelo identifica correctamente el tema y su sentimiento a la vez. Es el resultado principal del proyecto.'),
                'Equilibrio entre clases':('f1_macro_present','F1 macro de clases presentes','Da la misma importancia a cada clase presente en la evaluación. Permite ver mejor las dificultades con clases poco frecuentes.'),
                'Solo el aspecto':('aspect_f1_micro','F1 micro de aspectos','Evalúa si encuentra el tema mencionado, sin exigir que acierte también el sentimiento.')
            }
            choice=st.selectbox('¿Qué quieres comparar?',list(metrics),key='metrica_comparacion')
            column,label,explanation=metrics[choice]
            st.write(explanation)
            ranked=df[['name',column]].sort_values(column,ascending=False).copy()
            ranked['Puntuación']=ranked[column].map(lambda value:f'{value:.3f}'.replace('.',','))
            order=ranked['name'].tolist()
            fig=px.bar(ranked,x=column,y='name',orientation='h',text='Puntuación',color='name',color_discrete_map=MODEL_COLORS,category_orders={'name':order},labels={'name':'Modelo',column:label})
            fig.update_traces(textposition='outside',cliponaxis=False,width=.48,hovertemplate='%{y}<br>'+label+': %{x:.3f}<extra></extra>')
            fig.update_layout(height=310,showlegend=False,margin=dict(l=10,r=45,t=15,b=10),xaxis_title='Puntuación F1 · de 0 a 1',yaxis_title='',xaxis_range=[0,1],font_size=15)
            fig.update_xaxes(tickvals=[0,.25,.5,.75,1],ticktext=['0','0,25','0,50','0,75','1'])
            fig.update_yaxes(showgrid=False)
            top=ranked.iloc[0]
            st.plotly_chart(presentar_grafico(fig),width='stretch',config={'displayModeBar':False},alt=f"{label}: {top['name']} tiene el mayor valor, {top[column]:.3f}. Una barra más larga indica mejor resultado.")
            st.caption('Una barra más larga indica mejor resultado. F1 combina precisión y recuperación; no es el porcentaje de comentarios correctos.')
            st.write(f"**Mejor en esta métrica: {top['name']} · {top[column]:.3f}**")
        with st.container(border=True):
            st.subheader('Tabla de evaluación',icon=':material/table_chart:')
            table=df[['name','validation_f1_micro','f1_micro','f1_macro_present','aspect_f1_micro','precision','recall']].rename(columns={'name':'Modelo','validation_f1_micro':'F1 micro validación','f1_micro':'F1 micro prueba','f1_macro_present':'F1 macro prueba','aspect_f1_micro':'F1 aspectos','precision':'Precisión','recall':'Recall'})
            st.dataframe(table,hide_index=True,width='stretch',alt='Métricas de validación y prueba de LSTM, BiLSTM y BETO',column_config={col:st.column_config.NumberColumn(format='%.3f') for col in table.columns if col!='Modelo'})
        st.caption('Fuente: experimentos del proyecto en Colab. La selección del modelo se hizo con validación; F1 no equivale a accuracy.')
    else: st.warning('Falta comparacion.csv en la carpeta de modelos.')
elif page=='Historial y reportes':
    encabezado('Historial y reportes','Filtra tus comentarios y descarga los resultados en CSV o Excel.',':material/history:')
    st.caption('Los registros anteriores sin versión se identifican por separado.')
    rows=historial.leer()
    with st.container(border=True):
        c1,c2=st.columns([1,2])
        filtro=c1.selectbox('Filtrar por modelo',['Todos',*names])
        buscar=c2.text_input('Buscar en comentarios',placeholder='Escribe una palabra o frase')
    rows=[r for r in rows if (filtro=='Todos' or r['Modelo']==filtro) and buscar.casefold() in r['Comentario'].casefold()]
    st.metric('Comentarios encontrados',len(rows),border=True)
    if rows: mostrar(rows)
    else: st.info('No hay comentarios que coincidan con estos filtros.',icon=':material/search_off:')
    with st.expander('Eliminar historial local',icon=':material/delete:'):
        confirm=st.checkbox('Confirmo que deseo eliminar todos los análisis guardados')
        if st.button('Eliminar historial',disabled=not confirm,icon=':material/delete:'):
            historial.limpiar(); st.session_state.ultimo={}; st.rerun()
else:
    encabezado('¿Qué dicen los clientes?','Explora qué temas reciben elogios y cuáles reciben críticas en los comentarios analizados.',':material/space_dashboard:')
    rows=[r for r in historial.leer() if r['Modelo']==name and r.get('Version')==version]
    with st.container(horizontal=True):
        st.badge('Modelo '+name,icon=':material/memory:',color='blue')
        st.badge('Esta sesión' if WEB else 'Este equipo',icon=':material/database:',color='gray')
    st.caption('Indicadores del modelo '+name+' · '+version+'. Los análisis de otras versiones siguen disponibles en el historial.')
    if not rows:
        with st.container(border=True):
            st.subheader('Tu panel está listo',icon=':material/insights:')
            st.write('Analiza una opinión o importa un archivo para comenzar a visualizar resultados reales.')
            st.button('Probar mi primer comentario',type='primary',icon=':material/arrow_forward:',on_click=abrir_analisis)
        st.subheader('Cómo funciona',icon=':material/account_tree:')
        one,two,three=st.columns(3)
        with one.container(border=True,height='stretch'):
            st.badge('01 · Entrada',icon=':material/chat:',color='blue')
            st.write('Escribe una reseña o carga un archivo con comentarios en español.')
        with two.container(border=True,height='stretch'):
            st.badge('02 · Inferencia',icon=':material/psychology:',color='green')
            st.write('El modelo identifica aspectos y sentimientos en cada comentario.')
        with three.container(border=True,height='stretch'):
            st.badge('03 · Decisión',icon=':material/analytics:',color='orange')
            st.write('Explora tendencias, revisa ejemplos y exporta los resultados.')
        comparison=folder/'comparacion.csv'
        if comparison.exists():
            score=pd.read_csv(comparison).set_index('name').loc[name,'validation_f1_micro']
            st.caption(f'Modelo activo: {name} · F1 micro de validación: {score:.3f}. Datos del experimento en Colab.')
        aviso_modelo()
        st.stop()
    df=tabla(rows); d=df[df.Sentimiento!='Sin detección']; n=len(d); pos=int((d.Sentimiento=='Positivo').sum()); neg=int((d.Sentimiento=='Negativo').sum())
    a,b,c,e=st.columns(4)
    a.metric('Comentarios',len(rows),border=True)
    b.metric('Aspectos y sentimientos',n,border=True,help='Cada resultado une un tema (por ejemplo, comida) con un sentimiento (por ejemplo, positivo). Un comentario puede generar varios resultados.')
    c.metric('Menciones positivas',f'{100*pos/n:.1f}%' if n else '—',border=True)
    e.metric('Menciones negativas',neg,border=True)
    st.caption('Menciones positivas = pares positivos / total de pares detectados. No equivale al porcentaje de clientes satisfechos.')
    if n:
        left,right=st.columns([1,1.5])
        with left.container(border=True,height='stretch'):
            st.subheader('Balance de sentimientos',icon=':material/donut_large:')
            st.caption('Proporción de valoraciones detectadas; una opinión puede aportar varias.')
            counts=d.groupby('Sentimiento').size().reset_index(name='Menciones')
            fig=px.pie(counts,names='Sentimiento',values='Menciones',hole=.65,color='Sentimiento',color_discrete_map=CHART_SENTIMENT_COLORS)
            fig.update_traces(textinfo='percent+label',textfont_size=14,insidetextfont_color=['#FFFFFF' if sentiment=='Neutral' and not DARK else '#201B18' for sentiment in counts.Sentimiento])
            fig.update_layout(height=370,showlegend=False,margin=dict(l=15,r=15,t=20,b=20))
            st.plotly_chart(presentar_grafico(fig),width='stretch',alt='Proporción de valoraciones positivas, negativas y neutrales')
        with right.container(border=True,height='stretch'):
            st.subheader('¿Qué temas se mencionan?',icon=':material/grid_view:')
            st.caption('Cada casilla muestra cuántas valoraciones recibió el tema. Más intensidad de azul significa más menciones.')
            heat=pd.crosstab(d.Aspecto,d.Sentimiento).reindex(columns=['Positivo','Negativo','Neutral'],fill_value=0)
            fig=px.imshow(heat,text_auto=True,aspect='auto',color_continuous_scale=['#344653','#16A6E8'] if DARK else ['#E8F2FA','#008BCC'],labels={'x':'Sentimiento','y':'Tema','color':'Menciones'})
            fig.update_layout(height=max(370,45*len(heat)),margin=dict(l=5,r=5,t=10,b=10),coloraxis_showscale=False)
            st.plotly_chart(presentar_grafico(fig),width='stretch',alt='Cantidad de valoraciones de cada sentimiento para cada tema')
        st.subheader('Prioridades de revisión',icon=':material/priority_high:')
        tab=pd.crosstab(d.Aspecto,d.Sentimiento).reindex(columns=['Positivo','Negativo','Neutral'],fill_value=0); tab['Total']=tab.sum(axis=1); tab['% negativo']=100*tab.Negativo/tab.Total
        st.dataframe(tab.sort_values('Negativo',ascending=False),width='stretch',alt='Aspectos ordenados por número de menciones negativas')
        eligible=tab[(tab.Total>=5)&(tab.Negativo>0)].sort_values(['Negativo','% negativo'],ascending=False)
        if len(eligible): st.warning(f'Prioridad de revisión: {eligible.index[0]}. Regla: mínimo 5 pares, ordenar por cantidad de negativos y luego proporción. Revisar los comentarios antes de actuar.')
        else: st.info('No hay suficientes menciones negativas para priorizar un aspecto.')
        dated=d.copy(); dated['Fecha']=pd.to_datetime(dated.Fecha,errors='coerce'); dated=dated.dropna(subset=['Fecha'])
        if not dated.empty:
            dated['Mes']=dated.Fecha.dt.strftime('%Y-%m'); dated['positivo']=(dated.Sentimiento=='Positivo').astype(int); trend=dated.groupby('Mes').positivo.mean().mul(100).reset_index()
            with st.container(border=True):
                st.subheader('Evolución mensual',icon=':material/trending_up:')
                fig=px.line(trend,x='Mes',y='positivo',markers=True,labels={'positivo':'% menciones positivas'},color_discrete_sequence=[CHART_SENTIMENT_COLORS['Positivo']])
                fig.update_layout(height=320,margin=dict(l=10,r=10,t=10,b=10),paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(presentar_grafico(fig),width='stretch',alt='Porcentaje mensual de menciones positivas')
    else: st.info('No se detectaron pares por encima del umbral.')
    aviso_modelo()
