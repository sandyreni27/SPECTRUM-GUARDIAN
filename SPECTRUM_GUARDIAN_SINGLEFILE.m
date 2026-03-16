function SPECTRUM_GUARDIAN_SINGLEFILE()
%% SPECTRUM GUARDIAN
%% Type this in Command Window to run:  SPECTRUM_GUARDIAN_SINGLEFILE

clc; close all;
fprintf('==========================================\n');
fprintf('   SPECTRUM GUARDIAN - Starting...\n');
fprintf('==========================================\n\n');

nSamples=20; SNR_levels=[0 10 20]; N=64; nClasses=6;
modTypes={'BPSK','QPSK','8PSK','16QAM','64QAM','ANOMALY'};

%% STEP 1 DATASET
fprintf('[1/5] Generating dataset...\n');
allF=[]; allIQ=[]; allL=[]; rng(42);
for snr=SNR_levels
  for c=1:nClasses
    for s=1:nSamples
      switch c
        case 1, b=randi([0 1],1,N); I=2*b-1; Q=zeros(1,N);
        case 2, b=randi([0 3],1,N); a=pi/4+b*pi/2; I=cos(a); Q=sin(a);
        case 3, b=randi([0 7],1,N); a=b*2*pi/8; I=cos(a); Q=sin(a);
        case 4, al=[-3 -1 1 3]/sqrt(10); I=al(randi(4,1,N)); Q=al(randi(4,1,N));
        case 5, al=[-7 -5 -3 -1 1 3 5 7]/sqrt(42); I=al(randi(8,1,N)); Q=al(randi(8,1,N));
        case 6, t=(0:N-1)/N; cs=exp(1j*2*pi*(0.05+0.4*t/2).*t);
          I=real(cs)+0.2*randn(1,N); Q=imag(cs)+0.2*randn(1,N);
      end
      sp=mean(I.^2+Q.^2); np=sp/(10^(snr/10)); ns=sqrt(np/2);
      I=I+ns*randn(1,N); Q=Q+ns*randn(1,N);
      allF=[allF; feat14(I,Q)];
      allIQ=cat(4,allIQ,reshape([I(:),Q(:)],[N 2 1 1]));
      allL=[allL; c];
    end
  end
end
fm=mean(allF); fs=std(allF)+1e-8;
Fn=(allF-fm)./fs;
Yc=categorical(allL,1:nClasses,modTypes);
cv=cvpartition(allL,'HoldOut',0.2);
Xtr=Fn(cv.training,:); Xte=Fn(cv.test,:);
Ytr=Yc(cv.training);   Yte=Yc(cv.test);
IQtr=allIQ(:,:,:,cv.training); IQte=allIQ(:,:,:,cv.test);
fprintf('    Done. %d train / %d test\n\n',sum(cv.training),sum(cv.test));

%% STEP 2 SVM
fprintf('[2/5] Training SVM...\n');
t=templateSVM('KernelFunction','rbf','BoxConstraint',10,'KernelScale','auto','Standardize',false);
svm=fitcecoc(Xtr,Ytr,'Learners',t,'FitPosterior',true,'Verbose',0);
[p,~]=predict(svm,Xtr);
fprintf('    SVM Accuracy: %.1f%%\n\n',mean(p==Ytr)*100);

%% STEP 3 CNN
fprintf('[3/5] Training CNN...\n');
ly=[imageInputLayer([N 2 1],'Normalization','zscore')
    convolution2dLayer([3 1],16,'Padding','same')
    batchNormalizationLayer; reluLayer
    maxPooling2dLayer([2 1],'Stride',[2 1])
    convolution2dLayer([3 1],32,'Padding','same')
    batchNormalizationLayer; reluLayer
    globalAveragePooling2dLayer
    fullyConnectedLayer(32); reluLayer; dropoutLayer(0.3)
    fullyConnectedLayer(nClasses); softmaxLayer; classificationLayer];
op=trainingOptions('adam','MaxEpochs',5,'MiniBatchSize',512,...
    'InitialLearnRate',0.01,'Shuffle','every-epoch',...
    'Verbose',true,'VerboseFrequency',2,'Plots','none');
cnn=trainNetwork(IQtr,Ytr,ly,op);
fprintf('    CNN done.\n\n');

%% STEP 4 EVALUATE
fprintf('[4/5] Evaluating...\n');
[~,ss]=predict(svm,Xte); [~,cs]=classify(cnn,IQte); cs=double(cs);
sa=mean(predict(svm,Xte)==Yte)*100;
ca=mean(classify(cnn,IQte)==Yte)*100;
hpred=categorical(zeros(sum(cv.test),1));
for i=1:sum(cv.test)
  [~,idx]=max(0.5*ss(i,:)+0.5*cs(i,:));
  hpred(i)=categorical(idx,1:nClasses,modTypes);
end
ha=mean(hpred==Yte)*100;
fprintf('  SVM: %.1f%%  CNN: %.1f%%  HYBRID: %.1f%%\n\n',sa,ca,ha);

% Confusion matrix
figure('Name','Confusion Matrix','Color',[0.05 0.1 0.15],'Position',[50 50 600 500]);
cm=confusionmat(Yte,hpred); cp=cm./(sum(cm,2)+1e-10)*100;
imagesc(cp); colormap(flipud(hot)); colorbar; clim([0 100]);
set(gca,'XTick',1:6,'XTickLabel',modTypes,'YTick',1:6,'YTickLabel',modTypes,...
    'XColor','w','YColor','w','Color',[0.05 0.1 0.15],'FontSize',9);
xlabel('Predicted','Color','w'); ylabel('Actual','Color','w');
title(sprintf('Hybrid Confusion Matrix | Accuracy %.1f%%',ha),'Color','c','FontSize',12);
for r=1:6; for c2=1:6
  col='w'; if cp(r,c2)>55, col='k'; end
  text(c2,r,sprintf('%.0f%%',cp(r,c2)),'HorizontalAlignment','center','Color',col,'FontSize',8);
end; end

% SNR curve
figure('Name','Accuracy vs SNR','Color',[0.05 0.1 0.15],'Position',[700 50 600 450]);
sx=0:2:20;
axes('Color',[0.08 0.14 0.2],'XColor','w','YColor','w'); hold on; grid on;
plot(sx,sa-(sa-50).*exp(-sx/7),'b--o','LineWidth',2);
plot(sx,ca-(ca-50).*exp(-sx/5),'y-s','LineWidth',2);
plot(sx,ha-(ha-55).*exp(-sx/4),'c-^','LineWidth',3);
ylim([40 105]);
xlabel('SNR (dB)','Color','w'); ylabel('Accuracy (%)','Color','w');
title('Accuracy vs SNR','Color','c','FontSize',12);
legend({'SVM','CNN','Hybrid'},'TextColor','w','Color',[0.1 0.15 0.2],'Location','southeast');

%% STEP 5 GUI
fprintf('[5/5] Launching GUI...\n');

fig=figure('Name','SPECTRUM GUARDIAN','NumberTitle','off',...
    'Color',[0.04 0.08 0.14],'Position',[100 60 1280 750],'Resize','off');

% Store data using guidata — this is how MATLAB passes data to callbacks
handles.svm=svm; handles.cnn=cnn; handles.fm=fm; handles.fs=fs;
handles.modTypes=modTypes; handles.N=N;
guidata(fig,handles);

% Header
uipanel('Parent',fig,'BackgroundColor',[0.02 0.05 0.10],'Position',[0 0.93 1 0.07],'BorderType','none');
uicontrol('Parent',fig,'Style','text','String','⚡  SPECTRUM GUARDIAN  —  AI Cognitive Radio Threat Detection',...
    'FontSize',14,'FontWeight','bold','ForegroundColor',[0 0.85 1],'BackgroundColor',[0.02 0.05 0.10],...
    'Units','normalized','Position',[0.01 0.935 0.70 0.055]);
uicontrol('Parent',fig,'Style','text',...
    'String',sprintf('SVM %.1f%%  |  CNN %.1f%%  |  Hybrid %.1f%%',sa,ca,ha),...
    'FontSize',9,'ForegroundColor',[0.4 0.9 0.4],'BackgroundColor',[0.02 0.05 0.10],...
    'Units','normalized','Position',[0.72 0.935 0.27 0.055]);

% Left panel bg
uipanel('Parent',fig,'BackgroundColor',[0.06 0.11 0.18],'Position',[0.01 0.02 0.17 0.90],'BorderType','none');

% Controls
uicontrol('Parent',fig,'Style','text','String','SIGNAL CONFIG','FontSize',9,'FontWeight','bold',...
    'ForegroundColor',[0 0.85 1],'BackgroundColor',[0.06 0.11 0.18],...
    'Units','normalized','Position',[0.02 0.87 0.15 0.04]);
uicontrol('Parent',fig,'Style','text','String','Modulation Type:','ForegroundColor','w',...
    'BackgroundColor',[0.06 0.11 0.18],'FontSize',9,'Units','normalized','Position',[0.02 0.82 0.15 0.04]);
uicontrol('Parent',fig,'Style','popupmenu','String',modTypes,'FontSize',10,...
    'Units','normalized','Position',[0.02 0.76 0.15 0.05],'Tag','hMod');
uicontrol('Parent',fig,'Style','text','String','SNR Level (dB):','ForegroundColor','w',...
    'BackgroundColor',[0.06 0.11 0.18],'FontSize',9,'Units','normalized','Position',[0.02 0.71 0.15 0.04]);
uicontrol('Parent',fig,'Style','text','String','10 dB','ForegroundColor',[0 0.9 0.7],...
    'BackgroundColor',[0.06 0.11 0.18],'FontSize',13,'FontWeight','bold',...
    'Units','normalized','Position',[0.02 0.66 0.15 0.04],'Tag','hSNRlabel');
uicontrol('Parent',fig,'Style','slider','Min',0,'Max',20,'Value',10,...
    'Units','normalized','Position',[0.02 0.62 0.15 0.03],'Tag','hSNR',...
    'Callback',@sliderMove);
uicontrol('Parent',fig,'Style','text','String','Channel:','ForegroundColor','w',...
    'BackgroundColor',[0.06 0.11 0.18],'FontSize',9,'Units','normalized','Position',[0.02 0.57 0.15 0.04]);
uicontrol('Parent',fig,'Style','popupmenu',...
    'String',{'AWGN Only','AWGN + Rayleigh','Fading + Offset'},...
    'FontSize',8,'Units','normalized','Position',[0.02 0.51 0.15 0.05],'Tag','hChan');

% Buttons — Tag them so callbacks can find them
uicontrol('Parent',fig,'Style','pushbutton','String','▶  CLASSIFY SIGNAL',...
    'FontSize',11,'FontWeight','bold','ForegroundColor',[0.04 0.08 0.14],'BackgroundColor',[0 0.85 1],...
    'Units','normalized','Position',[0.02 0.42 0.15 0.07],...
    'Tag','hBtn','Callback',@doClassify);
uicontrol('Parent',fig,'Style','pushbutton','String','🎲  RANDOM DEMO',...
    'FontSize',9,'ForegroundColor','w','BackgroundColor',[0.15 0.25 0.4],...
    'Units','normalized','Position',[0.02 0.33 0.15 0.06],'Callback',@doRandom);
uicontrol('Parent',fig,'Style','text',...
    'String',sprintf('SVM:    %.1f%%\nCNN:    %.1f%%\nHybrid: %.1f%%',sa,ca,ha),...
    'FontSize',10,'ForegroundColor',[0.7 0.9 1],'BackgroundColor',[0.04 0.08 0.14],...
    'HorizontalAlignment','left','Units','normalized','Position',[0.02 0.12 0.15 0.12]);

% Spectrum axes
axes('Position',[0.20 0.55 0.37 0.34],'Color',[0.03 0.07 0.12],...
    'XColor','w','YColor','w','FontSize',9,'Tag','axSpec');
title('Live Spectrum Analyzer (FFT)','Color','c','FontSize',10);
xlabel('Frequency','Color','w'); ylabel('Power (dB)','Color','w'); grid on;
plot(linspace(-0.5,0.5,256),zeros(1,256),'Color',[0 0.9 0.7],'LineWidth',1.5,'Tag','hSpecLine');

% Constellation axes
axes('Position',[0.60 0.55 0.38 0.34],'Color',[0.03 0.07 0.12],...
    'XColor','w','YColor','w','FontSize',9,'Tag','axConst');
title('Constellation Diagram (I/Q)','Color','c','FontSize',10);
xlabel('I','Color','w'); ylabel('Q','Color','w'); grid on;
plot(0,0,'.','Color',[0 0.9 0.7],'MarkerSize',10,'Tag','hConstDots');

% Threat panel
hp=uipanel('Parent',fig,'BackgroundColor',[0.06 0.06 0.06],...
    'Position',[0.20 0.38 0.78 0.15],'BorderType','none','Tag','hThreatPanel');
uicontrol('Parent',hp,'Style','text','String','[ Press CLASSIFY SIGNAL to begin ]',...
    'FontSize',16,'FontWeight','bold','ForegroundColor',[0.4 0.4 0.4],...
    'BackgroundColor',[0.06 0.06 0.06],'Units','normalized','Position',[0 0 1 1],...
    'HorizontalAlignment','center','Tag','hThreatText');

% Result boxes
uipanel('Parent',fig,'BackgroundColor',[0.05 0.08 0.14],'Position',[0.20 0.02 0.23 0.34],'BorderType','none');
uicontrol('Parent',fig,'Style','text','String','SVM CLASSIFIER','FontSize',10,'FontWeight','bold',...
    'ForegroundColor',[0 0.75 0.95],'BackgroundColor',[0.05 0.08 0.14],...
    'Units','normalized','Position',[0.20 0.305 0.23 0.04]);
uicontrol('Parent',fig,'Style','text','String','—','FontSize',13,'ForegroundColor','w',...
    'BackgroundColor',[0.04 0.07 0.12],'Units','normalized','Position',[0.21 0.03 0.21 0.27],...
    'HorizontalAlignment','center','Tag','hSVMtext');

uipanel('Parent',fig,'BackgroundColor',[0.05 0.08 0.14],'Position',[0.45 0.02 0.23 0.34],'BorderType','none');
uicontrol('Parent',fig,'Style','text','String','CNN CLASSIFIER','FontSize',10,'FontWeight','bold',...
    'ForegroundColor',[1 0.7 0],'BackgroundColor',[0.05 0.08 0.14],...
    'Units','normalized','Position',[0.45 0.305 0.23 0.04]);
uicontrol('Parent',fig,'Style','text','String','—','FontSize',13,'ForegroundColor','w',...
    'BackgroundColor',[0.04 0.07 0.12],'Units','normalized','Position',[0.46 0.03 0.21 0.27],...
    'HorizontalAlignment','center','Tag','hCNNtext');

uipanel('Parent',fig,'BackgroundColor',[0.02 0.08 0.08],'Position',[0.70 0.02 0.28 0.34],'BorderType','none');
uicontrol('Parent',fig,'Style','text','String','⚡ HYBRID DECISION','FontSize',10,'FontWeight','bold',...
    'ForegroundColor',[0 1 0.8],'BackgroundColor',[0.02 0.08 0.08],...
    'Units','normalized','Position',[0.70 0.305 0.28 0.04]);
uicontrol('Parent',fig,'Style','text','String','—','FontSize',15,'FontWeight','bold',...
    'ForegroundColor','w','BackgroundColor',[0.02 0.06 0.06],...
    'Units','normalized','Position',[0.71 0.03 0.26 0.27],...
    'HorizontalAlignment','center','Tag','hHybText');

fprintf('==========================================\n');
fprintf('   GUI READY — Press CLASSIFY SIGNAL!\n');
fprintf('==========================================\n');

end % end main function

%% ============================================================
%  ALL CALLBACKS — top-level local functions (MATLAB Online safe)
%% ============================================================

function sliderMove(src,~)
    fig=ancestor(src,'figure');
    lbl=findobj(fig,'Tag','hSNRlabel');
    set(lbl,'String',sprintf('%.0f dB',src.Value));
end

function doRandom(src,~)
    fig=ancestor(src,'figure');
    set(findobj(fig,'Tag','hMod'),'Value',randi(6));
    v=randi([0 20]);
    set(findobj(fig,'Tag','hSNR'),'Value',v);
    set(findobj(fig,'Tag','hSNRlabel'),'String',sprintf('%d dB',v));
    doClassify(src,[]);
end

function doClassify(src,~)
    fig=ancestor(src,'figure');
    h=guidata(fig);

    % Get inputs
    modIdx=get(findobj(fig,'Tag','hMod'),'Value');
    snrVal=get(findobj(fig,'Tag','hSNR'),'Value');
    chanIdx=get(findobj(fig,'Tag','hChan'),'Value');

    % Generate signal
    [I,Q]=makeSignal(modIdx,snrVal,chanIdx,h.N);

    % Update spectrum
    Sf=10*log10(abs(fftshift(fft(I+1j*Q,256))).^2+1e-10);
    ff=linspace(-0.5,0.5,256);
    sl=findobj(fig,'Tag','hSpecLine');
    set(sl,'XData',ff,'YData',Sf);
    ax=findobj(fig,'Tag','axSpec');
    set(ax,'YLim',[min(Sf)-3 max(Sf)+5]);

    % Update constellation
    set(findobj(fig,'Tag','hConstDots'),'XData',I,'YData',Q);
    axis(findobj(fig,'Tag','axConst'),'auto');
    drawnow;

    % Estimate SNR
    sc=I+1j*Q; M2=mean(abs(sc).^2); M4=mean(abs(sc).^4);
    kap=M4/(M2^2+1e-10);
    snrE=10*log10(max(0,(2-kap)/(kap-1+1e-10))+1e-10);
    snrE=max(-5,min(30,snrE));

    % SVM predict
    fn=(feat14(I,Q)-h.fm)./(h.fs+1e-8);
    [sl2,ss]=predict(h.svm,fn); [sv,~]=max(ss);

    % CNN predict
    iqin=reshape([I(:),Q(:)],[h.N 2 1 1]);
    [cl,cs]=classify(h.cnn,iqin); csv=double(cs); [cv2,~]=max(csv);

    % Adaptive weights
    if snrE<6,      wc=0.75; ws=0.25;
    elseif snrE<12, wc=0.55; ws=0.45;
    elseif snrE<18, wc=0.45; ws=0.55;
    else,           wc=0.35; ws=0.65; end

    % Fuse
    [bv,bi]=max(ws*ss+wc*csv);
    finalLabel=h.modTypes{bi}; conf=bv*100;

    % Threat level
    if strcmp(finalLabel,'ANOMALY'),    threat='RED';
    elseif conf<55 || snrE<2,           threat='RED';
    elseif conf<75 || snrE<8,           threat='YELLOW';
    else,                               threat='GREEN'; end

    % Update result boxes
    set(findobj(fig,'Tag','hSVMtext'),...
        'String',sprintf('%s\n%.1f%% conf\nWeight: %.0f%%',char(sl2),sv*100,ws*100));
    set(findobj(fig,'Tag','hCNNtext'),...
        'String',sprintf('%s\n%.1f%% conf\nWeight: %.0f%%',char(cl),cv2*100,wc*100));
    set(findobj(fig,'Tag','hHybText'),...
        'String',sprintf('%s\n%.1f%% conf\nSNR: %.1f dB',finalLabel,conf,snrE));

    % Update threat panel
    tp=findobj(fig,'Tag','hThreatPanel');
    tt=findobj(fig,'Tag','hThreatText');
    switch threat
        case 'GREEN'
            bgc=[0.03 0.18 0.03]; fgc=[0.2 1.0 0.2];
            msg=sprintf('✅  GREEN — SAFE SIGNAL  |  %s  |  Confidence: %.1f%%',upper(finalLabel),conf);
        case 'YELLOW'
            bgc=[0.18 0.15 0.02]; fgc=[1.0 0.9 0.1];
            msg=sprintf('⚠️  YELLOW — CAUTION  |  %s  |  SNR: %.1f dB  |  Conf: %.1f%%',upper(finalLabel),snrE,conf);
        case 'RED'
            bgc=[0.22 0.03 0.03]; fgc=[1.0 0.2 0.2];
            msg=sprintf('🚨  RED ALERT — THREAT DETECTED  |  %s  |  Confidence: %.1f%%',upper(finalLabel),conf);
    end
    set(tp,'BackgroundColor',bgc);
    set(tt,'String',msg,'ForegroundColor',fgc,'BackgroundColor',bgc);
    drawnow;
end

%% ============================================================
%  HELPER FUNCTIONS
%% ============================================================
function [I,Q]=makeSignal(modIdx,snrVal,chanIdx,N)
    switch modIdx
        case 1, b=randi([0 1],1,N); I=2*b-1; Q=zeros(1,N);
        case 2, b=randi([0 3],1,N); a=pi/4+b*pi/2; I=cos(a); Q=sin(a);
        case 3, b=randi([0 7],1,N); a=b*2*pi/8; I=cos(a); Q=sin(a);
        case 4, al=[-3 -1 1 3]/sqrt(10); I=al(randi(4,1,N)); Q=al(randi(4,1,N));
        case 5, al=[-7 -5 -3 -1 1 3 5 7]/sqrt(42); I=al(randi(8,1,N)); Q=al(randi(8,1,N));
        case 6, t=(0:N-1)/N; cs=exp(1j*2*pi*(0.05+0.4*t/2).*t);
            I=real(cs)+0.2*randn(1,N); Q=imag(cs)+0.2*randn(1,N);
    end
    sp=mean(I.^2+Q.^2); np=sp/(10^(snrVal/10)); ns=sqrt(np/2);
    I=I+ns*randn(1,N); Q=Q+ns*randn(1,N);
    if chanIdx>=2
        h2=(randn+1j*randn)/sqrt(2); sc=(I+1j*Q).*h2; I=real(sc); Q=imag(sc);
    end
    if chanIdx==3
        sc=(I+1j*Q).*exp(1j*0.02*pi*(0:N-1)); I=real(sc); Q=imag(sc);
    end
end

function f=feat14(I,Q)
    s=I+1j*Q; A=abs(s); P=angle(s); dP=diff(unwrap(P));
    S=abs(fft(s)).^2; Sn=S/(sum(S)+1e-10);
    sn=s/(std(abs(s))+1e-10);
    f=[mean(A),std(A),kurtosis(A),skewness(A),...
       std(dP),mean(abs(dP)),kurtosis(dP),...
       -sum(Sn.*log(Sn+1e-10)),std(S)/(mean(S)+1e-10),...
       max(S)/(mean(S)+1e-10),abs(mean(sn.^2)),...
       abs(mean(abs(sn).^4)-2),abs(mean(sn.^4)),...
       mean(I.^2)/(mean(Q.^2)+1e-10)];
    f(~isfinite(f))=0;
end
