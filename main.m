#import <UIKit/UIKit.h>
#import <AVKit/AVKit.h>
#import <Metal/Metal.h>
static CIContext *safeContext(void){return [CIContext contextWithOptions:@{kCIContextUseSoftwareRenderer:@YES,kCIContextCacheIntermediates:@NO}];}
#import <AVFoundation/AVFoundation.h>
#import <CoreImage/CoreImage.h>
#import <CoreML/CoreML.h>
#import <Photos/Photos.h>
#import <PhotosUI/PhotosUI.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>
#import <Vision/Vision.h>
#import <math.h>
#import <stdlib.h>
// Optional image-to-image neural SR; only reconstructed pixels are replaced.
static CIImage *neuralSR(CIImage *image, MLModel *model, CIContext *ctx) {
    if (!model) return image;
    NSDictionary *inputs=model.modelDescription.inputDescriptionsByName;
    NSDictionary *outputs=model.modelDescription.outputDescriptionsByName;
    if(inputs.count!=1 || outputs.count!=1) return image;
    NSString *ik=inputs.allKeys.firstObject, *ok=outputs.allKeys.firstObject;
    MLFeatureDescription *inDesc=inputs[ik], *outDesc=outputs[ok];
    if(inDesc.type!=MLFeatureTypeImage || outDesc.type!=MLFeatureTypeImage) return image;
    MLImageConstraint *c=inDesc.imageConstraint;
    NSInteger w=c.pixelsWide,h=c.pixelsHigh;
    if(w<1 || h<1 || w>1024 || h>1024 || c.pixelFormatType!=kCVPixelFormatType_32BGRA) return image;
    CGRect ex=image.extent;
    CIImage *scaled=[[image imageByApplyingTransform:CGAffineTransformMakeTranslation(-ex.origin.x,-ex.origin.y)] imageByApplyingTransform:CGAffineTransformMakeScale(w/ex.size.width,h/ex.size.height)];
    CVPixelBufferRef b=NULL;
    if(CVPixelBufferCreate(NULL,w,h,kCVPixelFormatType_32BGRA,(__bridge CFDictionaryRef)@{(id)kCVPixelBufferIOSurfacePropertiesKey:@{}},&b)!=kCVReturnSuccess) return image;
    [ctx render:scaled toCVPixelBuffer:b];
    NSError *e=nil;
    MLDictionaryFeatureProvider *provider=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{ik:[MLFeatureValue featureValueWithPixelBuffer:b]} error:&e];
    id<MLFeatureProvider> result=provider?[model predictionFromFeatures:provider error:&e]:nil;
    CVPixelBufferRef out=[[result featureValueForName:ok] imageBufferValue];
    CIImage *answer=image;
    if(out && CVPixelBufferGetWidth(out)>w && CVPixelBufferGetHeight(out)>h){
        CIImage *sr=[CIImage imageWithCVPixelBuffer:out];
        answer=[[sr imageByApplyingTransform:CGAffineTransformMakeScale(ex.size.width/sr.extent.size.width,ex.size.height/sr.extent.size.height)] imageByApplyingTransform:CGAffineTransformMakeTranslation(ex.origin.x,ex.origin.y)];
    }
    CVPixelBufferRelease(b);
    return answer;
}
// Estimate dominant background translation from dense Vision optical flow.
static int compareFloat(const void *a,const void *b){float x=*(const float *)a,y=*(const float *)b;return (x>y)-(x<y);}
static BOOL backgroundMotion(CGImageRef previous, CGImageRef current, CGRect mask, CGPoint *motion){
    if(!previous||!current)return NO;
    // Flow from previous (source) to current (target).
    VNGenerateOpticalFlowRequest *r=[[VNGenerateOpticalFlowRequest alloc] initWithTargetedCGImage:current options:@{}];
    r.computationAccuracy=VNGenerateOpticalFlowRequestComputationAccuracyMedium;
    r.outputPixelFormat=kCVPixelFormatType_TwoComponent32Float;
    VNImageRequestHandler *h=[[VNImageRequestHandler alloc] initWithCGImage:previous options:@{}];
    if(![h performRequests:@[r] error:nil])return NO;
    VNPixelBufferObservation *o=(VNPixelBufferObservation *)r.results.firstObject;
    CVPixelBufferRef b=o.pixelBuffer;
    if(!b||CVPixelBufferGetPixelFormatType(b)!=kCVPixelFormatType_TwoComponent32Float)return NO;
    if(CVPixelBufferLockBaseAddress(b,kCVPixelBufferLock_ReadOnly)!=kCVReturnSuccess)return NO;
    size_t w=CVPixelBufferGetWidth(b), ht=CVPixelBufferGetHeight(b), stride=CVPixelBufferGetBytesPerRow(b);
    float xs[1024],ys[1024]; size_t n=0;
    CGRect excluded=CGRectInset(mask,-0.04,-0.04);
    for(size_t j=0;j<32;j++)for(size_t i=0;i<32;i++){
        size_t x=(size_t)((i+0.5)*w/32),y=(size_t)((j+0.5)*ht/32);
        if(CGRectContainsPoint(excluded,CGPointMake((x+0.5)/w,1-(y+0.5)/ht)))continue;
        const float *v=(const float *)((const uint8_t *)CVPixelBufferGetBaseAddress(b)+y*stride)+2*x;
        if(isfinite(v[0])&&isfinite(v[1])){xs[n]=v[0];ys[n]=v[1];n++;}
    }
    CVPixelBufferUnlockBaseAddress(b,kCVPixelBufferLock_ReadOnly);
    if(n<64||!w||!ht)return NO;
    qsort(xs,n,sizeof(float),compareFloat);qsort(ys,n,sizeof(float),compareFloat);
    // Reject non-uniform motion and large jumps rather than create ghosts.
    if(xs[3*n/4]-xs[n/4]>2.5||ys[3*n/4]-ys[n/4]>2.5)return NO;
    *motion=CGPointMake(xs[n/2]/w,-ys[n/2]/ht);
    return hypot(motion->x,motion->y)<0.045;
}
// Conservative temporal smoothing for a fixed mask. No camera stabilization.
@interface TemporalFilter : NSObject
@property(nonatomic,strong) CIImage *previousPatch;
@property(nonatomic,strong) NSData *previousSignature;
@property(nonatomic,strong) CIImage *previousFlowFrame;
@property(nonatomic) CMTime previousTime;
- (CIImage *)apply:(CIImage *)patch source:(CIImage *)source region:(CGRect)region time:(CMTime)time context:(CIContext *)ctx;
@end
@implementation TemporalFilter
- (CIImage *)apply:(CIImage *)patch source:(CIImage *)source region:(CGRect)region time:(CMTime)time context:(CIContext *)ctx {
    CGRect ex=source.extent;
    // Exclude the fixed overlay from the motion/scene-change signature.
    CIImage *cover=[[CIImage imageWithColor:[CIColor colorWithRed:0 green:0 blue:0 alpha:1]] imageByCroppingToRect:region];
    CIImage *small=[[cover imageByCompositingOverImage:source] imageByApplyingTransform:CGAffineTransformMakeTranslation(-ex.origin.x,-ex.origin.y)];
    small=[small imageByApplyingTransform:CGAffineTransformMakeScale(64.0/ex.size.width,64.0/ex.size.height)];
    NSMutableData *signature=[NSMutableData dataWithLength:64*64*4];
    CGColorSpaceRef cs=CGColorSpaceCreateDeviceRGB();
    [ctx render:small toBitmap:signature.mutableBytes rowBytes:64*4 bounds:CGRectMake(0,0,64,64) format:kCIFormatRGBA8 colorSpace:cs];
    CGColorSpaceRelease(cs);
    double dt=self.previousSignature?CMTimeGetSeconds(CMTimeSubtract(time,self.previousTime)):0;
    CIImage *filtered=patch;
    CIImage *flowInput=[[source imageByApplyingTransform:CGAffineTransformMakeTranslation(-ex.origin.x,-ex.origin.y)] imageByApplyingTransform:CGAffineTransformMakeScale(256.0/ex.size.width,256.0/ex.size.height)];
    CGImageRef currentFlow=[ctx createCGImage:flowInput fromRect:CGRectMake(0,0,256,256)];
    if(self.previousPatch && self.previousSignature && dt>0 && dt<=0.12 && CGRectEqualToRect(self.previousPatch.extent,patch.extent)) {
        const uint8_t *a=signature.bytes,*b=self.previousSignature.bytes;
        double sum=0; NSUInteger changed=0;
        for(NSUInteger i=0;i<64*64*4;i+=4){
            int d=MAX(abs((int)a[i]-(int)b[i]),MAX(abs((int)a[i+1]-(int)b[i+1]),abs((int)a[i+2]-(int)b[i+2])));
            sum+=d; if(d>18)changed++;
        }
        double mean=sum/(64*64), fraction=(double)changed/(64*64);
        // Reuse only in near-static scenes; disable on movement or cuts.
        double weight=0.65*MAX(0.0,1.0-MAX(mean/5.0,fraction/0.025));
        CIImage *prior=self.previousPatch;
        if(mean<22 && fraction<0.55 && self.previousFlowFrame && currentFlow){
            CGImageRef prev=[ctx createCGImage:self.previousFlowFrame fromRect:CGRectMake(0,0,256,256)];
            CGPoint delta=CGPointZero;
            CGRect norm=CGRectMake((region.origin.x-ex.origin.x)/ex.size.width,(region.origin.y-ex.origin.y)/ex.size.height,region.size.width/ex.size.width,region.size.height/ex.size.height);
            BOOL ok=backgroundMotion(prev,currentFlow,norm,&delta);
            if(prev)CGImageRelease(prev);
            if(ok){
                prior=[prior imageByApplyingTransform:CGAffineTransformMakeTranslation(delta.x*ex.size.width,delta.y*ex.size.height)];
                weight=MAX(weight,0.35*MAX(0.0,1.0-mean/22.0));
            }
        }
        CGRect overlap=CGRectIntersection(prior.extent,patch.extent);
        if(weight>0.01&&!CGRectIsEmpty(overlap)){
            CIImage *mixed=[[patch imageByApplyingFilter:@"CIDissolveTransition" withInputParameters:@{kCIInputTargetImageKey:prior,kCIInputTimeKey:@(weight)}] imageByCroppingToRect:overlap];
            filtered=[mixed imageByCompositingOverImage:patch];
        }
    }
    // Materialize the patch so the previous-frame graph never grows unbounded.
    CGRect bounds=CGRectIntegral(patch.extent);
    CGImageRef snapshot=[ctx createCGImage:filtered fromRect:bounds];
    self.previousPatch=nil; self.previousSignature=nil;
    self.previousFlowFrame=currentFlow?[CIImage imageWithCGImage:currentFlow]:nil;
    if(currentFlow)CGImageRelease(currentFlow);
    if(snapshot){
        CIImage *cached=[[CIImage imageWithCGImage:snapshot] imageByApplyingTransform:CGAffineTransformMakeTranslation(bounds.origin.x,bounds.origin.y)];
        CGImageRelease(snapshot);
        self.previousPatch=[cached imageByCroppingToRect:patch.extent];
        self.previousSignature=signature; self.previousTime=time;
        return self.previousPatch;
    }
    return filtered;
}
@end
// Tracks the user-selected rectangle in the original (not reconstructed) frames.
@interface OverlayTracker : NSObject
@property(nonatomic,strong) VNSequenceRequestHandler *sequence;
@property(nonatomic,strong) VNDetectedObjectObservation *observation;
@property(nonatomic) CMTime lastTime;
@property(nonatomic) CGRect lastRegion;
- (BOOL)regionForImage:(CIImage *)source time:(CMTime)time initial:(CGRect)initial context:(CIContext *)ctx result:(CGRect *)result;
@end
@implementation OverlayTracker
- (BOOL)regionForImage:(CIImage *)source time:(CMTime)time initial:(CGRect)initial context:(CIContext *)ctx result:(CGRect *)result {
    if(self.observation && CMTimeCompare(time,self.lastTime)==0){*result=self.lastRegion;return YES;}
    if(self.observation && CMTimeCompare(time,self.lastTime)<0)return NO;
    CGRect ex=source.extent;
    CGFloat scale=MIN(1.0,640.0/MAX(ex.size.width,ex.size.height));
    CIImage *small=[[source imageByApplyingTransform:CGAffineTransformMakeTranslation(-ex.origin.x,-ex.origin.y)] imageByApplyingTransform:CGAffineTransformMakeScale(scale,scale)];
    CGImageRef frame=[ctx createCGImage:small fromRect:small.extent];
    if(!frame)return NO;
    BOOL first=self.observation==nil;
    if(first){self.sequence=[VNSequenceRequestHandler new];self.observation=[VNDetectedObjectObservation observationWithBoundingBox:initial];}
    VNTrackObjectRequest *request=[[VNTrackObjectRequest alloc] initWithDetectedObjectObservation:self.observation];
    request.trackingLevel=VNRequestTrackingLevelAccurate;
    NSError *error=nil;
    BOOL ok=[self.sequence performRequests:@[request] onCGImage:frame error:&error];
    CGImageRelease(frame);
    VNDetectedObjectObservation *next=(VNDetectedObjectObservation *)request.results.firstObject;
    if(!ok||!next||next.confidence<0.5)return NO;
    CGRect r=CGRectIntersection(next.boundingBox,CGRectMake(0,0,1,1));
    if(CGRectIsNull(r)||CGRectIsEmpty(r)||r.size.width<initial.size.width*0.25||r.size.height<initial.size.height*0.25)return NO;
    self.observation=next;self.lastTime=time;self.lastRegion=first?initial:r;
    *result=self.lastRegion;return YES;
}
@end
// OCR at native resolution and overlapping tiles for small lettering.
static NSArray<NSValue *> *detectText(CGImageRef frame) {
 NSMutableArray *boxes=[NSMutableArray array]; size_t w=CGImageGetWidth(frame), h=CGImageGetHeight(frame);
 for(int pass=0;pass<5;pass++){
  CGRect tile=pass==0?CGRectMake(0,0,w,h):CGRectMake((pass-1)%2*w*.4,(pass-1)/2*h*.4,w*.6,h*.6);
  tile=CGRectIntegral(tile); CGImageRef crop=CGImageCreateWithImageInRect(frame,tile); if(!crop)continue;
  VNRecognizeTextRequest *r=[VNRecognizeTextRequest new]; r.recognitionLevel=VNRequestTextRecognitionLevelAccurate; r.minimumTextHeight=.005; r.usesLanguageCorrection=NO;
  VNImageRequestHandler *handler=[[VNImageRequestHandler alloc] initWithCGImage:crop options:@{}];
  if([handler performRequests:@[r] error:nil]) for(VNRecognizedTextObservation *o in r.results){
   if(o.confidence<.35)continue; CGRect b=o.boundingBox;
   b=CGRectMake((tile.origin.x+b.origin.x*tile.size.width)/w,1-(tile.origin.y+(1-CGRectGetMaxY(b))*tile.size.height)/h,b.size.width*tile.size.width/w,b.size.height*tile.size.height/h);
   b=CGRectIntersection(CGRectInset(b,-MAX(2.0/w,b.size.width*.04),-MAX(2.0/h,b.size.height*.15)),CGRectMake(0,0,1,1));
   BOOL duplicate=NO; for(NSValue *v in boxes){CGRect a=v.CGRectValue, i=CGRectIntersection(a,b); if(!CGRectIsNull(i)&&i.size.width*i.size.height> .65*MIN(a.size.width*a.size.height,b.size.width*b.size.height)){duplicate=YES;break;}}
   if(!duplicate&&!CGRectIsEmpty(b))[boxes addObject:[NSValue valueWithCGRect:b]];
  } CGImageRelease(crop);
 } return boxes;
}
// Graphic overlay candidates: multiscale contours in both contrast polarities.
// This is a proposal generator, not a trained logo classifier.
static NSArray<NSValue *> *detectOverlays(CGImageRef frame) {
 NSMutableArray<NSValue *> *boxes=[detectText(frame) mutableCopy];
 size_t w=CGImageGetWidth(frame), h=CGImageGetHeight(frame);
 for(int pass=0;pass<5;pass++){
  CGRect tile=CGRectIntegral(pass==0?CGRectMake(0,0,w,h):CGRectMake((pass-1)%2*w*.4,(pass-1)/2*h*.4,w*.6,h*.6));
  CGImageRef crop=CGImageCreateWithImageInRect(frame,tile); if(!crop)continue;
  for(int polarity=0;polarity<2;polarity++){
   VNDetectContoursRequest *r=[VNDetectContoursRequest new];
   r.maximumImageDimension=1024; r.contrastAdjustment=2.0; r.detectsDarkOnLight=polarity==0;
   VNImageRequestHandler *handler=[[VNImageRequestHandler alloc] initWithCGImage:crop options:@{}];
   if(![handler performRequests:@[r] error:nil])continue;
   VNContoursObservation *obs=(VNContoursObservation *)r.results.firstObject;
   for(VNContour *c in obs.topLevelContours){
    CGRect b=CGPathGetBoundingBox(c.normalizedPath);
    b=CGRectMake((tile.origin.x+b.origin.x*tile.size.width)/w,1-(tile.origin.y+(1-CGRectGetMaxY(b))*tile.size.height)/h,b.size.width*tile.size.width/w,b.size.height*tile.size.height/h);
    CGFloat area=b.size.width*b.size.height;
    if(area<.00004||area>.45||b.size.width*w<6||b.size.height*h<6||c.pointCount<8)continue;
    b=CGRectIntersection(CGRectInset(b,-MAX(3.0/w,b.size.width*.06),-MAX(3.0/h,b.size.height*.06)),CGRectMake(0,0,1,1));
    BOOL duplicate=NO; for(NSValue *v in boxes){CGRect a=v.CGRectValue,i=CGRectIntersection(a,b); if(!CGRectIsNull(i)&&i.size.width*i.size.height>.65*MIN(a.size.width*a.size.height,b.size.width*b.size.height)){duplicate=YES;break;}}
    if(!duplicate&&!CGRectIsEmpty(b)&&boxes.count<80)[boxes addObject:[NSValue valueWithCGRect:b]];
   }
  } CGImageRelease(crop);
 } return boxes;
}
#ifdef VE_FFMPEG
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libswscale/swscale.h>
static UIImage *veDecode(NSURL *url, NSString **diagnostic) {
 AVFormatContext *fmt=NULL; AVCodecContext *dec=NULL; AVPacket *pkt=NULL; AVFrame *frame=NULL; struct SwsContext *scale=NULL; UIImage *result=nil; int rc=0,stream=-1;
 if((rc=avformat_open_input(&fmt,url.fileSystemRepresentation,NULL,NULL))<0)goto done;
 if((rc=avformat_find_stream_info(fmt,NULL))<0)goto done;
 stream=av_find_best_stream(fmt,AVMEDIA_TYPE_VIDEO,-1,-1,NULL,0);if(stream<0){rc=stream;goto done;}
 const AVCodec *codec=avcodec_find_decoder(fmt->streams[stream]->codecpar->codec_id);if(!codec){rc=AVERROR_DECODER_NOT_FOUND;goto done;}
 dec=avcodec_alloc_context3(codec);if(!dec){rc=AVERROR(ENOMEM);goto done;}
 if((rc=avcodec_parameters_to_context(dec,fmt->streams[stream]->codecpar))<0)goto done;
 dec->thread_count=2;if((rc=avcodec_open2(dec,codec,NULL))<0)goto done;
 pkt=av_packet_alloc();frame=av_frame_alloc();if(!pkt||!frame){rc=AVERROR(ENOMEM);goto done;}
 for(int i=0;i<1000&&!result;i++){
 int read=av_read_frame(fmt,pkt);if(read<0){avcodec_send_packet(dec,NULL);}else if(pkt->stream_index==stream){avcodec_send_packet(dec,pkt);}av_packet_unref(pkt);
 while(avcodec_receive_frame(dec,frame)==0){
 int w=frame->width,h=frame->height;if(w<=0||h<=0)continue;double ratio=MIN(1.0,640.0/MAX(w,h));int dw=MAX(1,(int)(w*ratio)),dh=MAX(1,(int)(h*ratio));
 scale=sws_getCachedContext(scale,w,h,frame->format,dw,dh,AV_PIX_FMT_RGBA,SWS_BILINEAR,NULL,NULL,NULL);if(!scale)break;
 NSMutableData *pixels=[NSMutableData dataWithLength:(NSUInteger)dw*dh*4];uint8_t *planes[4]={pixels.mutableBytes,NULL,NULL,NULL};int strides[4]={dw*4,0,0,0};
 if(sws_scale(scale,(const uint8_t * const *)frame->data,frame->linesize,0,h,planes,strides)<=0)break;
 CGDataProviderRef provider=CGDataProviderCreateWithCFData((__bridge CFDataRef)pixels);CGColorSpaceRef cs=CGColorSpaceCreateDeviceRGB();CGImageRef image=CGImageCreate(dw,dh,8,32,dw*4,cs,kCGImageAlphaLast|kCGBitmapByteOrderDefault,provider,NULL,false,kCGRenderingIntentDefault);
 if(image){result=[UIImage imageWithCGImage:image];CGImageRelease(image);}CGColorSpaceRelease(cs);CGDataProviderRelease(provider);break;
 }if(read<0)break;
 }
 done: if(!result&&diagnostic){char msg[256]={0};av_strerror(rc<0?rc:AVERROR_INVALIDDATA,msg,sizeof(msg));*diagnostic=[NSString stringWithUTF8String:msg];}
 sws_freeContext(scale);av_frame_free(&frame);av_packet_free(&pkt);avcodec_free_context(&dec);avformat_close_input(&fmt);return result;
}
#endif

@interface Editor : UIViewController <PHPickerViewControllerDelegate,UIDocumentPickerDelegate>
@property(nonatomic,strong) NSURL *url;
@property(nonatomic,strong) UIImageView *preview;
@property(nonatomic,strong) UIView *box;
@property(nonatomic,strong) UILabel *status;
@property CGPoint start;
@property CGRect mask;
@property(nonatomic,strong) UIButton *run;
@property(nonatomic,strong) UISwitch *tracking;
@property(nonatomic,strong) UISwitch *enhancement;
@property(nonatomic,strong) UIButton *importButton;
@property(nonatomic) BOOL exporting;
@property(nonatomic,strong) NSArray<NSValue *> *detected;
@property(nonatomic,strong) UIButton *scan;
@property(nonatomic,strong) UIProgressView *progress;
@property(nonatomic,strong) UIButton *save;
@property(nonatomic,strong) UIButton *cancel;
@property(nonatomic,strong) NSURL *finishedURL;
@property(nonatomic,strong) AVAssetExportSession *session;
@property(nonatomic,strong) NSTimer *timer;
@property(nonatomic,strong) UISlider *sensitivity;
@end
@implementation Editor
- (void)viewDidLoad { [super viewDidLoad]; self.overrideUserInterfaceStyle=UIUserInterfaceStyleDark; self.view.backgroundColor=[UIColor colorWithRed:.045 green:.06 blue:.10 alpha:1]; self.view.tintColor=UIColor.systemTealColor;
 UIStackView *s=[[UIStackView alloc] init]; s.axis=UILayoutConstraintAxisVertical; s.spacing=8; s.translatesAutoresizingMaskIntoConstraints=NO; [self.view addSubview:s]; UILayoutGuide *g=self.view.safeAreaLayoutGuide; [NSLayoutConstraint activateConstraints:@[[s.topAnchor constraintEqualToAnchor:g.topAnchor constant:16],[s.leadingAnchor constraintEqualToAnchor:g.leadingAnchor constant:16],[s.trailingAnchor constraintEqualToAnchor:g.trailingAnchor constant:-16],[s.bottomAnchor constraintLessThanOrEqualToAnchor:g.bottomAnchor]]];
 UILabel *title=[UILabel new]; title.text=@"✦ VideoErase AI"; title.font=[UIFont boldSystemFontOfSize:30]; [s addArrangedSubview:title];
 UIButton *pick=[UIButton buttonWithType:UIButtonTypeSystem]; self.importButton=pick; [pick setTitle:@"Importar vídeo" forState:0]; [pick addTarget:self action:@selector(pick) forControlEvents:UIControlEventTouchUpInside]; [s addArrangedSubview:pick];
 self.preview=[UIImageView new]; self.preview.contentMode=UIViewContentModeScaleAspectFit; self.preview.backgroundColor=UIColor.blackColor; self.preview.userInteractionEnabled=YES; [s addArrangedSubview:self.preview]; [self.preview.heightAnchor constraintEqualToConstant:280].active=YES;
 self.box=[UIView new]; self.box.backgroundColor=[UIColor.systemRedColor colorWithAlphaComponent:.25]; self.box.layer.borderColor=UIColor.systemRedColor.CGColor; self.box.layer.borderWidth=2; self.box.userInteractionEnabled=NO; [self.preview addSubview:self.box]; [self.preview addGestureRecognizer:[[UIPanGestureRecognizer alloc] initWithTarget:self action:@selector(pan:)]];
 UILabel *trackLabel=[UILabel new]; trackLabel.text=@"Acompanhar elemento em movimento"; trackLabel.font=[UIFont systemFontOfSize:14]; self.tracking=[UISwitch new]; UIStackView *trackRow=[[UIStackView alloc] initWithArrangedSubviews:@[trackLabel,self.tracking]]; trackRow.axis=UILayoutConstraintAxisHorizontal; trackRow.alignment=UIStackViewAlignmentCenter; [s addArrangedSubview:trackRow];
 UILabel *srLabel=[UILabel new]; srLabel.text=@"Nitidez extra (IA, mais lento)"; srLabel.font=[UIFont systemFontOfSize:14]; self.enhancement=[UISwitch new]; UIStackView *srRow=[[UIStackView alloc] initWithArrangedSubviews:@[srLabel,self.enhancement]]; srRow.axis=UILayoutConstraintAxisHorizontal; srRow.alignment=UIStackViewAlignmentCenter; [s addArrangedSubview:srRow];
 self.scan=[UIButton buttonWithType:UIButtonTypeSystem]; [self.scan setTitle:@"Detectar textos e possíveis logos" forState:0]; [self.scan addTarget:self action:@selector(scanText) forControlEvents:UIControlEventTouchUpInside]; [s addArrangedSubview:self.scan];
 self.run=[UIButton buttonWithType:UIButtonTypeSystem]; [self.run setTitle:@"Reconstruir vídeo" forState:0]; [self.run addTarget:self action:@selector(process) forControlEvents:UIControlEventTouchUpInside]; self.run.enabled=NO; [s addArrangedSubview:self.run]; self.run.configuration=[UIButtonConfiguration filledButtonConfiguration]; [self.run setTitle:@"Reconstruir vídeo" forState:0];
 self.sensitivity=[UISlider new]; self.sensitivity.minimumValue=1;self.sensitivity.maximumValue=4;self.sensitivity.value=2; UILabel *sensitivityLabel=[UILabel new];sensitivityLabel.text=@"Sensibilidade de detecção";sensitivityLabel.font=[UIFont systemFontOfSize:12];[s addArrangedSubview:sensitivityLabel];[s addArrangedSubview:self.sensitivity];
 self.progress=[UIProgressView new];[s addArrangedSubview:self.progress];
 self.cancel=[UIButton buttonWithType:UIButtonTypeSystem];[self.cancel setTitle:@"Cancelar processamento" forState:0];[self.cancel addTarget:self action:@selector(cancelProcess) forControlEvents:UIControlEventTouchUpInside];self.cancel.hidden=YES;[s addArrangedSubview:self.cancel];
 self.save=[UIButton buttonWithType:UIButtonTypeSystem];[self.save setTitle:@"Exportar resultado" forState:0];[self.save addTarget:self action:@selector(saveResult) forControlEvents:UIControlEventTouchUpInside];self.save.hidden=YES;[s addArrangedSubview:self.save]; self.status=[UILabel new]; self.status.numberOfLines=0;self.status.font=[UIFont systemFontOfSize:13]; self.status.text=@"Importe um vídeo e marque a área fixa a remover."; [s addArrangedSubview:self.status]; }
- (void)pick {
 UIAlertController *m=[UIAlertController alertControllerWithTitle:@"Importar vídeo" message:nil preferredStyle:UIAlertControllerStyleAlert];
 [m addAction:[UIAlertAction actionWithTitle:@"Galeria" style:UIAlertActionStyleDefault handler:^(UIAlertAction *x){ PHPickerConfiguration *c=[[PHPickerConfiguration alloc] initWithPhotoLibrary:PHPhotoLibrary.sharedPhotoLibrary]; c.filter=[PHPickerFilter videosFilter]; c.selectionLimit=1; c.preferredAssetRepresentationMode=PHPickerConfigurationAssetRepresentationModeCurrent; PHPickerViewController *p=[[PHPickerViewController alloc] initWithConfiguration:c]; p.delegate=self; [self presentViewController:p animated:YES completion:nil]; }]];
 [m addAction:[UIAlertAction actionWithTitle:@"Arquivos" style:UIAlertActionStyleDefault handler:^(UIAlertAction *x){ UIDocumentPickerViewController *p=[[UIDocumentPickerViewController alloc] initForOpeningContentTypes:@[UTTypeMovie] asCopy:NO]; p.delegate=self; [self presentViewController:p animated:YES completion:nil]; }]];
 [m addAction:[UIAlertAction actionWithTitle:@"Importar por caminho (Filza)" style:UIAlertActionStyleDefault handler:^(UIAlertAction *x){dispatch_async(dispatch_get_main_queue(),^{[self importPath];});}]];
 [m addAction:[UIAlertAction actionWithTitle:@"Cancelar" style:UIAlertActionStyleCancel handler:nil]]; [self presentViewController:m animated:YES completion:nil];
}
- (void)logImport:(NSString *)message {
 NSString *line=[NSString stringWithFormat:@"%@ %@\n",[NSDate date],message];
 NSLog(@"VideoEraseAI %@",line);
 NSString *path=@"/var/mobile/Library/VideoEraseAI-import.log";
 @synchronized(self){NSFileHandle *h=[NSFileHandle fileHandleForWritingAtPath:path]; if(h){[h seekToEndOfFile];[h writeData:[line dataUsingEncoding:NSUTF8StringEncoding]];[h closeFile];}else{[line writeToFile:path atomically:YES encoding:NSUTF8StringEncoding error:nil];}}
}
- (void)importError:(NSError *)e {
 NSString *detail=e?[NSString stringWithFormat:@"%@ (%@ %ld)",e.localizedDescription,e.domain,(long)e.code]:@"Arquivo indisponível";
 [self logImport:detail];dispatch_async(dispatch_get_main_queue(),^{self.importButton.enabled=YES;self.status.text=[@"Falha ao importar: " stringByAppendingString:detail];});
}
- (NSURL *)importDestination:(NSString *)ext error:(NSError **)error {
 NSFileManager *fm=NSFileManager.defaultManager;
 NSArray *dirs=@[@"/var/mobile/Media/VideoEraseAI",@"/var/mobile/Library/VideoEraseAI/Imports",NSTemporaryDirectory()?:@"/var/mobile/Media"];
 for(NSString *dir in dirs){if([fm createDirectoryAtPath:dir withIntermediateDirectories:YES attributes:nil error:error]&&[fm isWritableFileAtPath:dir])return [NSURL fileURLWithPath:[dir stringByAppendingPathComponent:[NSUUID.UUID.UUIDString stringByAppendingPathExtension:ext.length?ext:@"mov"]]];}
 return nil;
}
- (void)previewVideo:(NSURL *)dst {
 dispatch_async(dispatch_get_main_queue(),^{self.status.text=@"Gerando prévia…";});
 dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{@autoreleasepool{
 @try {
 AVURLAsset *asset=[AVURLAsset URLAssetWithURL:dst options:nil];NSError *err=nil;
 AVAssetImageGenerator *g=[[AVAssetImageGenerator alloc] initWithAsset:asset];g.appliesPreferredTrackTransform=YES;g.maximumSize=CGSizeMake(640,640);
 CGImageRef im=[g copyCGImageAtTime:kCMTimeZero actualTime:NULL error:&err];
 if(!im)im=[g copyCGImageAtTime:CMTimeMake(1,10) actualTime:NULL error:&err];
 UIImage *preview=im?[UIImage imageWithCGImage:im]:nil;if(im)CGImageRelease(im);
 if(!preview){
 [self logImport:[NSString stringWithFormat:@"Prévia primária: %@",err]];
 AVAssetTrack *track=[asset tracksWithMediaType:AVMediaTypeVideo].firstObject;
 AVAssetReader *reader=track?[[AVAssetReader alloc] initWithAsset:asset error:&err]:nil;
 if(reader){AVAssetReaderTrackOutput *out=[[AVAssetReaderTrackOutput alloc] initWithTrack:track outputSettings:@{(id)kCVPixelBufferPixelFormatTypeKey:@(kCVPixelFormatType_32BGRA)}];
 if([reader canAddOutput:out]){[reader addOutput:out];if([reader startReading]){CMSampleBufferRef sample=[out copyNextSampleBuffer];if(sample){CVImageBufferRef buf=CMSampleBufferGetImageBuffer(sample);if(buf){CIImage *ci=[[CIImage imageWithCVPixelBuffer:buf] imageByApplyingTransform:track.preferredTransform];CGRect ex=ci.extent;CGFloat scale=MIN(1.0,640.0/MAX(ex.size.width,ex.size.height));ci=[[ci imageByApplyingTransform:CGAffineTransformMakeTranslation(-ex.origin.x,-ex.origin.y)] imageByApplyingTransform:CGAffineTransformMakeScale(scale,scale)];CGImageRef frame=[safeContext() createCGImage:ci fromRect:ci.extent];if(frame){preview=[UIImage imageWithCGImage:frame];CGImageRelease(frame);}}CFRelease(sample);}[reader cancelReading];}else err=reader.error;}}
 }
 #ifdef VE_FFMPEG
 if(!preview){NSString *why=nil;preview=veDecode(dst,&why);if(!preview){[self logImport:why?:@"FFmpeg sem quadro"];err=[NSError errorWithDomain:@"FFmpeg" code:6 userInfo:@{NSLocalizedDescriptionKey:why?:@"Sem quadro"}];}else [self logImport:@"Prévia FFmpeg pronta"];}
 #endif
 if(!preview){[self importError:[NSError errorWithDomain:@"VideoErase.Preview" code:5 userInfo:@{NSLocalizedDescriptionKey:[NSString stringWithFormat:@"Não foi possível decodificar a prévia: %@",err?:@"sem quadro"]}]];return;}
 [self logImport:@"Prévia pronta"];dispatch_async(dispatch_get_main_queue(),^{self.url=dst;self.detected=nil;self.preview.image=preview;self.box.frame=CGRectZero;self.mask=CGRectZero;self.run.enabled=NO;self.importButton.enabled=YES;self.status.text=@"Arraste sobre o texto ou logo.";});
 }@catch(NSException *ex){[self importError:[NSError errorWithDomain:@"VideoErase.Preview" code:2 userInfo:@{NSLocalizedDescriptionKey:ex.reason?:@"Erro na prévia"}]];}
 }});
}
- (void)copyVideo:(NSURL *)src {
 @try {if(!src){[self importError:nil];return;}NSError *e=nil;BOOL scoped=[src startAccessingSecurityScopedResource];NSURL *dst=[self importDestination:src.pathExtension error:&e];BOOL ok=NO;
 if(dst){NSFileCoordinator *coord=[[NSFileCoordinator alloc] initWithFilePresenter:nil];__block NSError *copyError=nil;__block BOOL copied=NO;[coord coordinateReadingItemAtURL:src options:0 error:&e byAccessor:^(NSURL *url){copied=[NSFileManager.defaultManager copyItemAtURL:url toURL:dst error:&copyError];}];ok=copied;if(copyError)e=copyError;}
 if(scoped)[src stopAccessingSecurityScopedResource];if(!ok){[self importError:e];return;}[self logImport:@"Cópia concluída"];[self previewVideo:dst];
 }@catch(NSException *ex){[self importError:[NSError errorWithDomain:@"VideoErase.Copy" code:1 userInfo:@{NSLocalizedDescriptionKey:ex.reason?:@"Erro na cópia"}]];}
}
- (void)picker:(PHPickerViewController *)p didFinishPicking:(NSArray<PHPickerResult *> *)results {
 NSString *identifier=results.firstObject.assetIdentifier;
 [p dismissViewControllerAnimated:YES completion:^{
 if(!results.count)return;
 if(!identifier){self.status.text=@"Selecione um vídeo local ou use Importar por caminho (Filza).";return;}
 self.importButton.enabled=NO;self.run.enabled=NO;self.status.text=@"Lendo vídeo da fototeca…";
 [PHPhotoLibrary requestAuthorizationForAccessLevel:PHAccessLevelReadWrite handler:^(PHAuthorizationStatus status){
 if(status!=PHAuthorizationStatusAuthorized && status!=PHAuthorizationStatusLimited){[self importError:[NSError errorWithDomain:@"VideoErase" code:3 userInfo:@{NSLocalizedDescriptionKey:@"Autorize o acesso à fototeca ou use Filza."}]];return;}
 PHAsset *asset=[PHAsset fetchAssetsWithLocalIdentifiers:@[identifier] options:nil].firstObject;
 if(!asset){[self importError:nil];return;}
 PHAssetResource *resource=nil;for(PHAssetResource *r in [PHAssetResource assetResourcesForAsset:asset]){if(r.type==PHAssetResourceTypeVideo){resource=r;break;}}
 if(!resource){[self importError:nil];return;}
 NSError *e=nil;NSURL *dst=[self importDestination:resource.originalFilename.pathExtension error:&e];if(!dst){[self importError:e];return;}
 PHAssetResourceRequestOptions *opts=[PHAssetResourceRequestOptions new];opts.networkAccessAllowed=YES;
 [[PHAssetResourceManager defaultManager] writeDataForAssetResource:resource toFile:dst options:opts completionHandler:^(NSError *error){if(error){[self importError:error];return;}[self logImport:@"Fototeca: arquivo original exportado"];[self previewVideo:dst];
 }];
 }];
 }];
}
- (void)importPath {
 UIAlertController *a=[UIAlertController alertControllerWithTitle:@"Importar por caminho (Filza)" message:@"Cole o caminho completo de um vídeo local." preferredStyle:UIAlertControllerStyleAlert];
 [a addTextFieldWithConfigurationHandler:^(UITextField *t){t.placeholder=@"/var/mobile/Media/…/video.mp4";t.autocorrectionType=UITextAutocorrectionTypeNo;t.autocapitalizationType=UITextAutocapitalizationTypeNone;}];
 [a addAction:[UIAlertAction actionWithTitle:@"Cancelar" style:UIAlertActionStyleCancel handler:nil]];
 [a addAction:[UIAlertAction actionWithTitle:@"Importar" style:UIAlertActionStyleDefault handler:^(UIAlertAction *x){NSString *path=[a.textFields.firstObject.text stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];if(![path hasPrefix:@"/"]){[self importError:nil];return;}self.importButton.enabled=NO;self.run.enabled=NO;self.status.text=@"Importando arquivo local…";dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{[self copyVideo:[NSURL fileURLWithPath:path]];});}]];
 [self presentViewController:a animated:YES completion:nil];
}
- (void)documentPicker:(UIDocumentPickerViewController *)p didPickDocumentsAtURLs:(NSArray<NSURL *> *)urls {
 [self logImport:@"Arquivos: seleção recebida"];if(!urls.count)return;self.importButton.enabled=NO;self.run.enabled=NO;self.status.text=@"Importando arquivo…";[self copyVideo:urls.firstObject];
}
- (void)scanText {
 if(!self.preview.image.CGImage)return; self.scan.enabled=NO; self.run.enabled=NO; self.status.text=@"Detectando textos e contornos…";
 UIImage *image=self.preview.image; float sensitivity=self.sensitivity.value; dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{ NSMutableArray *found=[detectOverlays(image.CGImage) mutableCopy]; @autoreleasepool { CIImage *ci=[CIImage imageWithCGImage:image.CGImage]; CIImage *boost=[ci imageByApplyingFilter:@"CIColorControls" withInputParameters:@{kCIInputSaturationKey:@0,kCIInputContrastKey:@(sensitivity)}]; CGImageRef enhanced=[safeContext() createCGImage:boost fromRect:boost.extent]; if(enhanced){for(NSValue *v in detectOverlays(enhanced)){if(![found containsObject:v]&&found.count<80)[found addObject:v];}CGImageRelease(enhanced);} } dispatch_async(dispatch_get_main_queue(),^{ self.scan.enabled=YES; if(self.preview.image!=image)return; self.detected=found; self.mask=CGRectZero; self.box.frame=CGRectZero; self.run.enabled=NO;
 if(!found.count){self.status.text=@"Nenhuma região detectada. Marque a logo manualmente.";return;}
 UIAlertController *a=[UIAlertController alertControllerWithTitle:@"Possíveis textos e logos" message:@"Escolha uma região. Contornos podem ser objetos comuns; confirme a seleção em vermelho." preferredStyle:UIAlertControllerStyleAlert];
 for(NSUInteger j=0;j<MIN(found.count,80);j++){ CGRect b=[found[j] CGRectValue]; [a addAction:[UIAlertAction actionWithTitle:[NSString stringWithFormat:@"Região %lu (%.0f%%, %.0f%%)",(unsigned long)j+1,b.origin.x*100,(1-CGRectGetMaxY(b))*100] style:UIAlertActionStyleDefault handler:^(UIAlertAction *action){ self.mask=b; CGRect fit=AVMakeRectWithAspectRatioInsideRect(self.preview.image.size,self.preview.bounds); self.box.frame=CGRectMake(fit.origin.x+b.origin.x*fit.size.width,fit.origin.y+(1-CGRectGetMaxY(b))*fit.size.height,b.size.width*fit.size.width,b.size.height*fit.size.height); self.run.enabled=YES; self.status.text=@"Confira a seleção antes de exportar."; }]]; }
 [a addAction:[UIAlertAction actionWithTitle:@"Cancelar" style:UIAlertActionStyleCancel handler:nil]]; [self presentViewController:a animated:YES completion:nil]; }); });
}
- (void)pan:(UIPanGestureRecognizer *)p { if(self.exporting||!self.preview.image)return; CGRect fit=AVMakeRectWithAspectRatioInsideRect(self.preview.image.size,self.preview.bounds); CGPoint q=[p locationInView:self.preview]; q.x=MAX(CGRectGetMinX(fit),MIN(CGRectGetMaxX(fit),q.x)); q.y=MAX(CGRectGetMinY(fit),MIN(CGRectGetMaxY(fit),q.y)); if(p.state==UIGestureRecognizerStateBegan)self.start=q; CGRect r=CGRectMake(MIN(q.x,self.start.x),MIN(q.y,self.start.y),fabs(q.x-self.start.x),fabs(q.y-self.start.y)); self.box.frame=r; self.mask=CGRectMake((r.origin.x-fit.origin.x)/fit.size.width,1-(CGRectGetMaxY(r)-fit.origin.y)/fit.size.height,r.size.width/fit.size.width,r.size.height/fit.size.height); self.run.enabled=r.size.width>3&&r.size.height>3; }
- (void)cancelProcess {[self.session cancelExport];}
- (void)saveResult {if(self.finishedURL){UIActivityViewController *share=[[UIActivityViewController alloc] initWithActivityItems:@[self.finishedURL] applicationActivities:nil];[self presentViewController:share animated:YES completion:nil];}}
- (void)process { if(self.exporting||!self.url||CGRectIsEmpty(self.mask))return; self.run.enabled=NO; self.save.hidden=YES; self.finishedURL=nil;self.progress.progress=0; self.status.text=@"Carregando modelo local…"; NSURL *modelURL=[[NSBundle mainBundle] URLForResource:@"Inpaint" withExtension:@"mlmodelc"]; NSError *err=nil; MLModelConfiguration *config=[MLModelConfiguration new];config.computeUnits=MLComputeUnitsCPUOnly; MLModel *model=modelURL?[MLModel modelWithContentsOfURL:modelURL configuration:config error:&err]:nil; if(!model){self.status.text=@"Modelo Core ML Inpaint.mlmodelc ausente. Instale um modelo compatível; nenhum borrão será aplicado."; self.run.enabled=YES; return;} NSURL *srURL=[[NSBundle mainBundle] URLForResource:@"SuperResolution" withExtension:@"mlmodelc"]; MLModel *srModel=(self.enhancement.isOn&&srURL)?[MLModel modelWithContentsOfURL:srURL configuration:config error:nil]:nil; CGRect initialMask=self.mask; BOOL trackingEnabled=self.tracking.isOn; OverlayTracker *tracker=[OverlayTracker new]; NSLock *frameLock=[NSLock new]; AVURLAsset *asset=[AVURLAsset URLAssetWithURL:self.url options:nil]; CIContext *ctx=safeContext(); if(!ctx||![asset tracksWithMediaType:AVMediaTypeVideo].count){self.status.text=@"Decodificação nativa indisponível para reconstrução.";self.run.enabled=YES;return;} NSLock *lock=[NSLock new]; __block BOOL failed=NO; TemporalFilter *temporal=[TemporalFilter new];
 AVVideoComposition *comp=[AVVideoComposition videoCompositionWithAsset:asset applyingCIFiltersWithHandler:^(AVAsynchronousCIImageFilteringRequest *req){ @autoreleasepool { [frameLock lock]; @try { CIImage *src=req.sourceImage; CGRect mask=initialMask; if(trackingEnabled && ![tracker regionForImage:src time:req.compositionTime initial:initialMask context:ctx result:&mask]){ [lock lock]; failed=YES; [lock unlock]; [req finishWithError:[NSError errorWithDomain:@"VideoErase" code:3 userInfo:@{NSLocalizedDescriptionKey:@"Rastreamento perdido ou quadros fora de ordem. Tente um trecho menor ou modo fixo."}]]; return; } CGRect ex=src.extent; CGRect region=CGRectMake(ex.origin.x+mask.origin.x*ex.size.width,ex.origin.y+mask.origin.y*ex.size.height,mask.size.width*ex.size.width,mask.size.height*ex.size.height); CIImage *local=[src imageByApplyingTransform:CGAffineTransformMakeTranslation(-ex.origin.x,-ex.origin.y)]; CIImage *scaled=[local imageByApplyingTransform:CGAffineTransformMakeScale(800/ex.size.width,800/ex.size.height)]; CGRect mr=CGRectMake(mask.origin.x*800,mask.origin.y*800,mask.size.width*800,mask.size.height*800); CIImage *black=[[CIImage imageWithColor:[CIColor colorWithRed:0 green:0 blue:0]] imageByCroppingToRect:CGRectMake(0,0,800,800)]; CIImage *white=[[CIImage imageWithColor:[CIColor colorWithRed:1 green:1 blue:1]] imageByCroppingToRect:mr]; CIImage *m=[white imageByCompositingOverImage:black]; CVPixelBufferRef a=NULL,b=NULL; NSDictionary *attrs=@{(id)kCVPixelBufferIOSurfacePropertiesKey:@{}}; CVPixelBufferCreate(NULL,800,800,kCVPixelFormatType_32BGRA,(__bridge CFDictionaryRef)attrs,&a); CVPixelBufferCreate(NULL,800,800,kCVPixelFormatType_OneComponent8,(__bridge CFDictionaryRef)attrs,&b); if(!a||!b){if(a)CVPixelBufferRelease(a);if(b)CVPixelBufferRelease(b);[lock lock];failed=YES;[lock unlock];[req finishWithError:[NSError errorWithDomain:@"VideoErase" code:1 userInfo:nil]];return;} [ctx render:scaled toCVPixelBuffer:a]; [ctx render:m toCVPixelBuffer:b bounds:CGRectMake(0,0,800,800) colorSpace:NULL]; NSError *e=nil; MLDictionaryFeatureProvider *input=[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"image":[MLFeatureValue featureValueWithPixelBuffer:a],@"mask":[MLFeatureValue featureValueWithPixelBuffer:b]} error:&e]; [lock lock]; id<MLFeatureProvider> output=input?[model predictionFromFeatures:input error:&e]:nil; [lock unlock]; CVPixelBufferRef result=[[output featureValueForName:@"output"] imageBufferValue]; if(result){CIImage *out=[CIImage imageWithCVPixelBuffer:result]; if(srModel){ CGRect contextRect=CGRectIntersection(CGRectInset(mr,-MAX(32,mr.size.width*.2),-MAX(32,mr.size.height*.2)),out.extent); CIImage *enhanced=neuralSR([out imageByCroppingToRect:contextRect],srModel,ctx); out=[enhanced imageByCompositingOverImage:out]; } out=[out imageByApplyingTransform:CGAffineTransformMakeScale(ex.size.width/out.extent.size.width,ex.size.height/out.extent.size.height)]; out=[out imageByApplyingTransform:CGAffineTransformMakeTranslation(ex.origin.x,ex.origin.y)]; [lock lock]; CIImage *patch=[temporal apply:[out imageByCroppingToRect:region] source:src region:region time:req.compositionTime context:ctx]; [lock unlock]; [req finishWithImage:[patch imageByCompositingOverImage:src] context:ctx];}else{[lock lock];failed=YES;[lock unlock];[req finishWithError:e?:[NSError errorWithDomain:@"VideoErase" code:2 userInfo:nil]];} CVPixelBufferRelease(a);CVPixelBufferRelease(b); } @finally { [frameLock unlock]; } }}];
 AVAssetExportSession *session=[[AVAssetExportSession alloc] initWithAsset:asset presetName:AVAssetExportPresetHighestQuality]; if(!session){self.status.text=@"Vídeo incompatível.";self.run.enabled=YES;return;} session.videoComposition=comp; session.outputFileType=AVFileTypeMPEG4; session.outputURL=[NSURL fileURLWithPath:[NSTemporaryDirectory() stringByAppendingPathComponent:[NSUUID.UUID.UUIDString stringByAppendingPathExtension:@"mp4"]]]; self.exporting=YES; self.importButton.enabled=NO; self.scan.enabled=NO; self.status.text=@"Processando vídeo…";self.session=session;self.cancel.hidden=NO; NSDate *started=[NSDate date]; __weak Editor *weakSelf=self; self.timer=[NSTimer scheduledTimerWithTimeInterval:.5 repeats:YES block:^(NSTimer *timer){Editor *ed=weakSelf;if(!ed)return;float p=session.progress;ed.progress.progress=p;double eta=p>.01?(-started.timeIntervalSinceNow)*(1-p)/p:0;ed.status.text=[NSString stringWithFormat:@"Reconstruindo %.1f%% · %@",p*100,p>.01?[NSString stringWithFormat:@"~%.0f s restantes",eta]:@"calculando tempo"]; }]; [session exportAsynchronouslyWithCompletionHandler:^{dispatch_async(dispatch_get_main_queue(),^{[self.timer invalidate];self.timer=nil;self.session=nil;self.cancel.hidden=YES;self.exporting=NO; self.importButton.enabled=YES; self.scan.enabled=YES; self.run.enabled=YES;if(session.status!=AVAssetExportSessionStatusCompleted||failed){self.status.text=session.error.localizedDescription?:@"Falha no modelo.";return;} self.finishedURL=session.outputURL;self.progress.progress=1;self.save.hidden=NO;self.status.text=@"100% · Confira o resultado antes de exportar."; AVPlayerViewController *player=[AVPlayerViewController new];player.player=[AVPlayer playerWithURL:session.outputURL];[self presentViewController:player animated:YES completion:^{[player.player play];}];});}]; }
@end
@interface App : UIResponder <UIApplicationDelegate>
@property(nonatomic,strong) UIWindow *window;
@end
@implementation App
- (BOOL)application:(UIApplication *)app didFinishLaunchingWithOptions:(NSDictionary *)opts {self.window=[[UIWindow alloc] initWithFrame:UIScreen.mainScreen.bounds];self.window.rootViewController=[Editor new];[self.window makeKeyAndVisible];return YES;}
@end
int main(int argc,char **argv){@autoreleasepool{return UIApplicationMain(argc,argv,nil,NSStringFromClass(App.class));}}
