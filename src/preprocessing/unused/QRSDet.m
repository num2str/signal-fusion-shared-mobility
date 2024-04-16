function RPeaks = QRSDet(ecgM, rawECG, fs)
    
    num_of_points_in_360_ms = fs/1000*360; 

    %% Rule 1 
    % Rule: Ignore all peaks that precede or follow larger peaks by less 
    % than 200 ms
    [detPeaks, detPeakLocs] = findpeaks(ecgM, 'MINPEAKDISTANCE', round(0.2*fs));
    
    absECG = abs(rawECG -mean(rawECG)); 
    
    gradientECG = gradient(rawECG);
    
    %% ------- plot -----------------
%     clf('reset')
%     plot(rawECG*1000)
%     hold on 
%     plot(absECG*1000)
%     plot(ecgM)
%     
%     plot(detPeakLocs, detPeaks, 'o', 'color', 'red'); 
    %% -----------------------------
    
    isDetPeakNoise = zeros(length(detPeaks),1); 
    
    RHeights = zeros(1,8);
    noiseHeights = zeros(1,8);
    RToR = ones(1,8).*fs; 
    
    %% initial R-Heights-Estimations
    if length(ecgM) < round(8*fs)
        endVal = floor(length(ecgM)/fs);  
    else
        endVal = 8;
    end
    
    for i = 1:endVal 
        RHeights(i) = max(ecgM((i-1)*fs +1 : round(i*fs))); 
    end
    
    for i = 1:length(detPeaks)
        
        heightThresh = (mean(RHeights) + mean(noiseHeights))/2; 
        meanRToR = mean(RToR);  
        
        %% Rule 2: Check if original signal had positive & negative slopes
        %locate peak in ecg
        start = detPeakLocs(i)-round(0.2*fs); 
        if start < 2
            start = 2; 
        end
        stop = detPeakLocs(i)+round(0.2*fs); 
        if stop > length(rawECG) -1
            stop = length(rawECG) - 1;
        end
        
        [~,relInd] = max(absECG(start:stop)); 
        absInd = relInd + start - 1; 
        detPeakLocs(i) = absInd; 
        
        isSlopeBeforeOK = absInd > 2 && absECG(absInd-2) < absECG(absInd); 
        isSlopeAfterOK = absInd < length(absECG)-2 && absECG(absInd + 2) < absECG(absInd); 
        if  ~isSlopeBeforeOK || ~isSlopeAfterOK
            isDetPeakNoise(i) = 1; 
            
        else 
            %% Rule 3 is not used ( as described in documentation ) 

            %% Rule 4: Check if Peak is higher than threshold
            if detPeaks(i) < heightThresh
                isDetPeakNoise(i) = 1; 
                noiseHeights(end+1) = detPeaks(i); 
                if (length(noiseHeights) > 8) 
                    noiseHeights = noiseHeights(2:end);
                end
            else

                RHeights(end+1) = detPeaks(i); 
                RHeights = RHeights(2:end); 

            end
        end
        %% Rule 5: Back search for R-Peak if none was found
        % Rule: "If no QRS has been detected within 1.5 R-to-R intervals, 
        % there was a peak that was larger  than  half  the  detection  
        % threshold,  and  the  peak  followed  the  preceding detection by 
        % at least 360 ms, classify that peak as a QRS complex.

        % find last peak index of a peak not considered noise
        if i == 1
            last = 0; 
        else
            j = i-1;

            while j > 0 && isDetPeakNoise(j) == 1
               j = j-1;
            end

            if j == 0
                last = 0; 
            else 
                last = detPeakLocs(j);
            end
        end

        % check noisy peaks in between: if they fulfill criteria delete the
        % noise hint
        isInBetween = false; 
        if (detPeakLocs(i) - last) > meanRToR * 1.5
            j = i-1; 
            over = false; 
            while ~over
                if j <= 1
                    over = true; 
                else
                    if isDetPeakNoise(j) == 1
                        if detPeaks(j) > heightThresh/2 && ...
                                (detPeakLocs(j) - last) > num_of_points_in_360_ms
                            isDetPeakNoise(j) = 0; 
                            isInBetween = true; 
                            %last = detPeakLocs(j);
                        end
                        j = j-1; 
                    else
                        over = true; 
                    end
                end
            end
        end
        
        if ~isDetPeakNoise(i)
            RToR(end+1) = detPeakLocs(i) - last;
            RToR = RToR(2:end);
        end
        
    end 
    
    
    
    %% build array of R peaks not considered noise
    RPeaks = []; 
    for i = 1:length(detPeaks)
        if(isDetPeakNoise(i) == 0)
            RPeaks(end+1) = detPeakLocs(i); 
        end
    end
    
%     plot(RPeaks, rawECG(RPeaks)*1000, 'o', 'color', 'red', 'MarkerFaceColor', 'red'); 
end

