"""Generate the LIBERO figures from the recorded results. Run in official/.
Use the project env plus reportlab 4.4.4 and PyMuPDF 1.26.5."""
from pathlib import Path
import json, os
from statistics import mean, stdev
import av
import pymupdf
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from math import atan2, cos, sin

out=Path(os.environ.get('FIGURES_DIR','../output/pdf'))
out.mkdir(parents=True,exist_ok=True)
W,H=1260,892
for key,name in [('R','Regular'),('B','Bold')]:
    fm.registerFont(TTFont(key,'/usr/share/fonts/truetype/liberation/LiberationSans-'+name+'.ttf'))
C=Canvas(str(out/'LIBERO_policy.pdf'),pagesize=(W,H))
C.setTitle('Латентные действия и управление роботом на LIBERO')
C.setAuthor('LIBERO')
navy='#10263E'
sub='#455F76'
rule='#CDDAE3'
white='#FFFFFF'
teal='#006A59'
blue='#1C58A1'
orange='#A94714'
pal={'train':('#E4F6F0','#49A28D',teal),'freeze':('#EBF3FD','#79A6DA',blue),
     'tune':('#FFF1E4','#D99157',orange),'base':('#F4F7FA','#B4C7D6',navy)}
def txt(x,y,s,n=18,font='R',color=navy,align='l',maxw=None):
    if maxw and fm.stringWidth(s,font,n)>maxw:
        raise ValueError((s,round(fm.stringWidth(s,font,n)),maxw))
    C.setFont(font,n)
    C.setFillColor(HexColor(color))
    {'l':C.drawString,'c':C.drawCentredString,'r':C.drawRightString}[align](x,H-y,s)
def rect(x,y,w,h,fill,stroke=None,r=0):
    C.setFillColor(HexColor(fill))
    C.setStrokeColor(HexColor(stroke or fill))
    C.setLineWidth(1.3)
    C.roundRect(x,H-y-h,w,h,r,fill=1,stroke=int(bool(stroke)))
def line(x,y,u,v,col=rule,w=1.2):
    C.setStrokeColor(HexColor(col));C.setLineWidth(w);C.line(x,H-y,u,H-v)
def arrow(x,y,u,v,col=sub):
    t=atan2(v-y,u-x)
    line(x,y,u-5*cos(t),v-5*sin(t),col,2)
    a=C.beginPath();a.moveTo(u,H-v)
    for k in (-1,1):
        a.lineTo(u-10*cos(t)-k*4.4*sin(t),H-v+10*sin(t)-k*4.4*cos(t))
    a.close();C.setFillColor(HexColor(col));C.drawPath(a,stroke=0,fill=1)
def block(x,y,w,h,title,small='',kind='base',n=19):
    bg,edge,ink=pal[kind];rect(x,y,w,h,bg,edge,8)
    txt(x+w/2,y+h/2+(6 if not small else -3),title,n,'B',ink,'c',w-10)
    if small:txt(x+w/2,y+h/2+19,small,18,'R',ink,'c',w-9)
def fmt(v,n=1):
    return f'{v:.{n}f}'.replace('.',',')
frames={}
path=next(Path('data').glob('libero_object_no*/videos/chunk-000/observation.images.image/episode_000000.mp4'))
assert 0 in json.loads(Path('split/rgb/episodes.json').read_text())['train/object']
with av.open(str(path)) as video:
    for i,fr in enumerate(video.decode(video=0)):
        if i in (79,82):frames[i]=ImageReader(fr.to_image())
        if i==82:break

def marker(x,y,col,square):
    if square:rect(x-5,y-5,10,10,col,white,1)
    else:
        C.setFillColor(HexColor(col));C.setStrokeColor(HexColor(white));C.setLineWidth(1.3);C.circle(x,H-y,6,stroke=1,fill=1)
def key(x,y,col,name,square):
    line(x,y,x+41,y,col,3);marker(x+20.5,y,col,square)
    txt(x+53,y+6,name,21,'B',col)
def heading(title,number):
    rect(0,0,W,H,white)
    txt(58,55,'LIBERO',18,'B',teal)
    txt(1202,55,f'{number} / 6',17,'R',sub,'r')
    txt(58,116,title,42,'B',navy,maxw=1144)
def subtitle(s):
    txt(58,159,s,22,'R',sub,maxw=1144)
def stage(y,num,title):
    txt(58,y,'Stage '+num,21,'B',teal)
    txt(189,y,title,25,'B',maxw=1013)
def flow(y,items):
    last=None
    for x,w,title,label,kind in items:
        if last is not None:arrow(last+7,y,x-7,y)
        block(x,y-38,w,76,title,label,kind,20)
        last=x+w

runs=json.loads(Path('../results/lap.json').read_text())
bc=json.loads(Path('../results/bc.json').read_text())
rows=runs['results']
assert [r['seed'] for r in rows]==[42,43,44]
assert all(r['config']=='B' and r['n']==200 and r['z']==150000 and r['lr']==1e-4 for r in rows)
steps=list(range(10,81,10))
bc_steps=[10,20,40,60,80]
suites=('spatial','object','goal','10')
paper=92.50  # What Matters, table 1, AE + LAP on LIBERO. See SETUP.md.
table_url='https://carldegio.github.io/latent_action.github.io/downloads/table-1.csv'
lap_avg=100*runs['mean']
bc_avg=100*bc['bc_80000_test']['mean']
def cite(url,title):
    txt(58,856,title,16,'R',blue,maxw=1144)
    C.linkURL(url,(58,H-862,58+fm.stringWidth(title,'R',16),H-838),relative=0)

heading('Пайплайн обучения политики на LIBERO',1)
subtitle('Политика получает текущий RGB-кадр и текстовую инструкцию. Обучаем 7,54 млн параметров')
for x,k,lab in [(58,'freeze','Замороженные веса'),(380,'train','Обучение с нуля'),(664,'tune','Дообучение весов из Stage II')]:
    bg,edge,ink=pal[k]
    rect(x,190,20,18,bg,edge,3)
    txt(x+32,206,lab,20,'B',ink)

stage(281,'I','Модель латентных действий (LAM) восстанавливает кадр через 1–3 шага')
for i,x,label in [(79,58,'t'),(82,163,'t + 3')]:
    C.drawImage(frames[i],x,H-399,90,90)
    txt(x+45,421,label,17,'B',sub,'c')
arrow(262,354,301,354)
flow(354,[(308,200,'IDM','два кадра','train'),(552,164,'Вектор z','64 значения','base'),
          (760,180,'FDM','кадр t и z','train'),(984,218,'Прогноз','будущий кадр','base')])
line(58,446,1202,446)
stage(500,'II','Предобучение политики на латентных действиях')
stage(727,'III','Дообучение политики на командах робота (LAP)')
for y,kind,count in [(574,'train',1),(802,'tune',8)]:
    latent=count==1
    end=('Прогноз z','L1 по меткам IDM','base') if latent else ('Декодер','8 команд по 7 чисел','train')
    flow(y,[(58,230,'DINOv2 и MiniLM','кадр и инструкция','freeze'),
            (328,170,'Проекторы','768 / 384 → 256',kind),
            (538,205,'BAKU','1 токен действия' if latent else '8 токенов действий',kind),
            (783,155,'Голова z',f'{count} × 64',kind),(978,224,*end)])
txt(58,653,'Замороженная IDM даёт метку z по кадрам t и t + 3. Политика предсказывает z без будущего кадра.',20,'R',sub,maxw=1144)
line(58,679,1202,679)
C.showPage()

heading('Наша реализация и методика What Matters',2)
subtitle('Заморозили энкодеры, чтобы при замене RGB на графы в LAM сохранить входные признаки политики')
columns=[58,366,779]
for x,lab in zip(columns,['Параметр','What Matters','Наша реализация']):
    txt(x,225,lab,23,'B',teal if x==779 else navy)
line(58,243,1202,243,navy,1.5)
def compare(y,label,author,ours):
    cells=[s.split('|') for s in (label,author,ours)]
    height=62 if max(map(len,cells))==1 else 88
    for j,(x,cell) in enumerate(zip(columns,cells)):
        for i,s in enumerate(cell):
            txt(x,y+height/2+7+(i-(len(cell)-1)/2)*27,s,20,'B' if j==0 else 'R',
                navy if j==0 else sub,maxw=[296,398,423][j])
    line(58,y+height,1202,y+height)
    return y+height
y=243
for entry in [
    ('LAM (Stage I)','LAPO, AdaWorld AE, z размерности 64','LAPO, AdaWorld AE, z размерности 64'),
    ('Данные для Stage I и II','RoboTwin и LIBERO-Plus','LIBERO, 1 214 демонстраций'),
    ('Основа политики','Дообучение Qwen3-VL-4B','BAKU с нуля, 8 слоёв,|4 головы внимания, ширина 256'),
    ('Визуальный энкодер','В составе Qwen3-VL','DINOv2 ViT-B/14, заморожен'),
    ('Текстовый энкодер','В составе Qwen3-VL','MiniLM-L6-v2, заморожен'),
    ('Число шагов I / II / III','150 000 / 150 000 / 80 000','40 000 / 150 000 / 80 000'),
    ('Команды (Stage III)','LIBERO, 8 команд по 7 значений','LIBERO, 8 команд по 7 значений'),
    ('Тест LAP в симуляторе','40 задач по 50 начальных состояний,|3 запуска','Те же 40 задач по 50 состояний,|3 запуска с разными seed')]:
    y=compare(y,*entry)
cite('https://github.com/XizoB/LAM/tree/03dd8120854110f0cf4fc6eb441a6ad963cb97a6','Настройки авторов взяты из опубликованных конфигураций What Matters for Latent Actions in Robot Learning.')
C.showPage()
heading('Зачем сравнивать LAP с Direct BC?',3)
subtitle('Проверяем, помогает ли предобучение на z, когда обе политики видят одни и те же демонстрации')
def method(y,label,color,first,second):
    txt(58,y,label,25,'B',color,maxw=155)
    txt(238,y,first,22,'R',navy,maxw=964)
    txt(238,y+33,second,21,'R',sub,maxw=964)
method(227,'LAP',teal,
       'Сначала обучаем политику предсказывать z, затем дообучаем на командах робота.',
       'Для теста выбираем веса с наибольшей долей успехов на валидации в каждом запуске.')
method(326,'Direct BC',orange,
       'Обучаем ту же политику с нуля на командах робота (behavior cloning).',
       'Пропускаем Stage I и II. Для теста берём финальные веса после 80 тыс. шагов.')

txt(58,438,'Время обучения и оценки по этапам',26,'B')
cols=(58,465,915,1190)
for i,s in enumerate(['Этап','Объём','LAP','Direct BC']):
    txt(cols[i],488,s,21,'B',teal if i==2 else orange if i==3 else sub,'r' if i>1 else 'l')
line(58,505,1202,505,navy,1.4)
# Measured active time, rounded to minutes. See EXPERIMENTS.md and both queue logs.
for i,entry in enumerate([
    ('Stage I. Обучение LAM','40 тыс. шагов','5 ч 08 мин','—'),
    ('Stage II. Предсказание z','150 тыс. шагов','109–114 мин','—'),
    ('Stage III. Команды робота','80 тыс. шагов','67 мин','64 мин'),
    ('Валидация в симуляторе','200 эпизодов за замер','7–8 мин','7–9 мин'),
    ('Тест в симуляторе','2 000 эпизодов','62–72 мин','67 мин')]):
    y=542+51*i
    for j,s in enumerate(entry):
        txt(cols[j],y,s,21,'B' if j==0 else 'R',navy if j!=1 else sub,
            'r' if j>1 else 'l',[396,247,180,220][j])
    line(58,y+15,1202,y+15)
txt(58,807,'LAM обучили один раз на полной H100. Для обучения и оценки каждой политики использовали одну H100 MIG.',19,'R',sub,maxw=1144)
txt(58,842,'Валидация LAP шла параллельно со Stage III. Время указано без подготовки признаков.',19,'R',sub,maxw=1144)
C.showPage()

heading('Результаты на тесте LIBERO',4)
subtitle('Для каждой политики провели 2 000 эпизодов на одних и тех же стартах (40 задач × 50 начальных состояний)')
txt(58,226,'Доля успешных эпизодов, %',24,'B')
xs=[70,426,582,717,865,1180]
for j,t in enumerate(['Метод','Spatial','Object','Goal','Long','Среднее']):
    txt(xs[j],279,t,21,'B',sub,'r' if j else 'l')
line(58,297,1202,297,navy,1.4)
bcvals=[100*bc['bc_80000_test'][k] for k in suites]+[bc_avg]
lapvals=[mean(r['suites'][k] for r in rows)*100 for k in suites]+[lap_avg]
for idx,(label,vals,other,col) in enumerate([('Direct BC',bcvals,lapvals,orange),('LAP',lapvals,bcvals,teal)]):
    y=342+70*idx
    txt(xs[0],y,label,23,'B',col)
    for j,(a,b) in enumerate(zip(vals,other),1):
        s=fmt(a,2 if j==5 else 1)
        if idx and j==5:s+=' ± '+fmt(runs['sample_sd']*100,2)
        txt(xs[j],y,s,24 if j==5 else 22,'B' if a>b or j==5 else 'R',col if a>b else navy,'r')
    line(58,y+24,1202,y+24)
txt(58,493,'Для LAP приводим среднее и стандартное отклонение по трём запускам. Для Direct BC есть один запуск.',21,'R',sub,maxw=1144)
txt(58,597,'Результат авторов What Matters на LIBERO',24,'B')
line(58,618,1202,618,navy,1.4)
txt(58,695,fmt(paper,2)+'%',45,'B',navy)
txt(281,669,'Авторы использовали Qwen3-VL-4B и метод LAP с моделью AE.',21,'B',navy,maxw=921)
txt(281,710,f'Разрыв с нашей политикой LAP составляет {fmt(paper-lap_avg,2)} п. п. Различаются и архитектура,',20,'R',sub,maxw=921)
txt(281,742,'и данные предобучения, поэтому выделить вклад одного фактора нельзя.',20,'R',sub,maxw=921)
cite(table_url,'What Matters for Latent Actions in Robot Learning, таблица 1, строка AE, столбец LAP для LIBERO.')
C.showPage()

heading('Доля успешных эпизодов на валидации',5)
subtitle('После 10 тыс. шагов на командах лидирует LAP. К 20 тыс. шагов Direct BC выходит вперёд')
key(58,222,teal,'LAP, среднее ± 1 SD по трём запускам',False)
key(568,222,orange,'Direct BC, один запуск',True)
txt(1202,229,'Успешные эпизоды, %',19,'R',sub,'r')
left,right,top,bottom=119,1069,272,626
X=lambda k:left+(k-10)*(right-left)/70
Y=lambda a:bottom-(a-30)*(bottom-top)/50
for level in range(30,81,10):
    line(left,Y(level),right,Y(level),rule if level>30 else sub)
    txt(left-17,Y(level)+7,str(level),19,'R',sub,'r')
for k in steps:
    txt(X(k),bottom+30,str(k),19,'R',sub,'c')
def curve(k):
    return [100*r['curves']['B'+str(r['seed'])][str(k*1000)]/r['n'] for r in rows]
avg=[mean(curve(k)) for k in steps]
sd=[stdev(curve(k)) for k in steps]
bc_y=[100*bc[f'bc_{k*1000}_val']['mean'] for k in bc_steps]
assert all((avg[steps.index(k)]>v)==(k==10) for k,v in zip(bc_steps,bc_y))
C.saveState()
C.setFillColor(HexColor('#4CB69A'))
C.setFillAlpha(.2)
band=C.beginPath()
points=[(X(k),H-Y(v+s)) for k,v,s in zip(steps,avg,sd)]+[(X(k),H-Y(v-s)) for k,v,s in reversed(list(zip(steps,avg,sd)))]
band.moveTo(*points[0])
for point in points[1:]:band.lineTo(*point)
band.close()
C.drawPath(band,fill=1,stroke=0)
C.restoreState()
for ks,ys,col,square in [(steps,avg,teal,False),(bc_steps,bc_y,orange,True)]:
    for i in range(1,len(ks)):
        line(X(ks[i-1]),Y(ys[i-1]),X(ks[i]),Y(ys[i]),col,3.8)
    for k,j in zip(ks,ys):marker(X(k),Y(j),col,square)
    txt(right+18,Y(ys[-1])+7,fmt(ys[-1])+'%',21,'B',col)
txt(594,703,'Шаги обучения на командах робота (Stage III), тыс.',21,'B',navy,'c')
line(58,740,1202,740)
txt(58,785,'Для каждого замера в симуляторе проводим 200 эпизодов на один запуск (40 задач × 5 начальных состояний).',20,'R',sub,maxw=1144)
txt(58,825,'К началу Stage III у LAP уже есть 150 тыс. шагов предобучения на z. Direct BC начинает с нуля.',20,'R',sub,maxw=1144)
C.showPage()

heading('Что нас беспокоит',6)
def concern(y,num,topic,body):
    txt(58,y,num,30,'B',teal)
    txt(123,y,topic,30,'B',navy,maxw=1078)
    for i,s in enumerate(body):
        txt(123,y+62+40*i,s,25,'R',sub,maxw=1078)

concern(227,'1.','Direct BC показывает результат лучше, чем LAP',[
    f'Политика, обученная сразу на физических действиях, достигает {fmt(bc_avg,2)}% success rate,',
    f'а с предобучением на латентных действиях — {fmt(lap_avg,2)}%. В текущей постановке',
    'преимущество использования латентных действий не наблюдается.'])
line(58,476,1202,476)
concern(562,'2.','Большой разрыв с результатами авторов What Matters',[
    f'Авторы достигают {fmt(paper,1)}% success rate, мы — {fmt(lap_avg,2)}%. Есть опасение, что даже если',
    'графовые представления позволят получить более качественные латентные',
    'действия, наша политика не сможет в полной мере использовать их преимущества.'])
C.showPage()
C.save()
with pymupdf.open(out/'LIBERO_policy.pdf') as doc:
    assert len(doc)==6
    for page,name in zip(doc,['pipeline','protocol','compute','results','dynamics','questions']):
        page.get_pixmap(matrix=pymupdf.Matrix(2,2)).save(out/(name+'.png'))
        assert all(t not in page.get_text() for t in ('RGB-LAP',' v1',' v2','�'))
        for x0,y0,x1,y1,*_ in page.get_text('words'):
            assert 0<x0<x1<W and 0<y0<y1<H
print('LAP, BC',avg,bc_y, 'Test',lapvals,bcvals)
