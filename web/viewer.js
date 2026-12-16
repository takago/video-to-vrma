import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {VRMLoaderPlugin, VRMUtils} from '@pixiv/three-vrm';
const canvas=document.querySelector('#vrm');
const renderer=new THREE.WebGLRenderer({canvas,antialias:true}); renderer.setPixelRatio(Math.min(devicePixelRatio,2));
const scene=new THREE.Scene(); scene.background=new THREE.Color(0x202630); const camera=new THREE.PerspectiveCamera(35,1,.01,100); camera.position.set(0,1.2,3.4);camera.lookAt(0,.9,0);
scene.add(new THREE.HemisphereLight(0xffffff,0x666677,2));const light=new THREE.DirectionalLight(0xffffff,2);light.position.set(1,3,4);scene.add(light);
let vrm=null, rest=null, generation=0; const loader=new GLTFLoader();loader.register(p=>new VRMLoaderPlugin(p));
let lastPose=null;
function applyPose(rotations,root){
    if(!vrm||!rotations)return;
    for(const [name,q] of Object.entries(rotations)){
        const bone=vrm.humanoid.getNormalizedBoneNode(name);if(bone)bone.quaternion.fromArray(q);
    }
    const hips=vrm.humanoid.getNormalizedBoneNode('hips');
    if(hips&&rest&&root){hips.position.copy(rest);hips.position.addScaledVector(new THREE.Vector3(root[0],root[1]-.95,root[2]),rest.y/.95);}
}
window.captureViewer={
    async load(source){
        const g=++generation;
        let bytes;
        if(typeof source==='string'){
            const response=await fetch(source,{cache:'no-cache'});
            if(!response.ok)throw Error('HTTP '+response.status+' (Milo)');
            bytes=await response.arrayBuffer();
        }else{bytes=await source.arrayBuffer();}
        if(g!==generation)return false;
        const gltf=await loader.parseAsync(bytes,'');
        const next=gltf.userData.vrm;
        if(!next){VRMUtils.deepDispose(gltf.scene);throw Error('VRMではありません');}
        if(g!==generation){VRMUtils.deepDispose(next.scene);return false;}
        VRMUtils.rotateVRM0(next);
        if(vrm){scene.remove(vrm.scene);VRMUtils.deepDispose(vrm.scene);}
        vrm=next;scene.add(vrm.scene);
        const hips=vrm.humanoid.getNormalizedBoneNode('hips');rest=hips?.position.clone();
        if(lastPose)applyPose(...lastPose);
        return true;
    },
    pose(rotations,root){if(!rotations)return;lastPose=[rotations,root];applyPose(rotations,root);}
};
const clock=new THREE.Clock();renderer.setAnimationLoop(()=>{const w=canvas.clientWidth,h=canvas.clientHeight;if(w&&h){const size=renderer.getSize(new THREE.Vector2());if(size.x!==w||size.y!==h){renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix()}}vrm?.update(Math.min(clock.getDelta(),.05));renderer.render(scene,camera)});
